# Copyright (C) 2026 Luminous Dynamics
# SPDX-License-Identifier: AGPL-3.0-or-later
"""AMemGym BaseAgent compatibility shim for a local MACE Rust JSONL sidecar.

This is an integration boundary only. Memory policy and state remain in the
Rust sidecar; this Python adapter does not implement a second memory backend.
"""

from __future__ import annotations

import json
import math
import os
import selectors
import time
import weakref
import shlex
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

try:  # AMemGym is an external, pinned evaluation dependency.
    from amemgym.assistants.base import BaseAgent
except ImportError:  # Permit adapter unit tests without installing AMemGym.
    class BaseAgent:  # type: ignore[no-redef]
        pass


PROTOCOL_VERSION = "mace_amemgym_jsonl_v1"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_MESSAGE_BYTES = 16 * 1024 * 1024


class MaceBridgeError(RuntimeError):
    """Raised when the local Rust sidecar fails the versioned bridge contract."""




def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _terminate_process(process: subprocess.Popen[bytes]) -> None:
    """Best-effort cleanup used both explicitly and by weakref.finalize."""
    try:
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()
    except OSError:
        pass
    if process.poll() is None:
        try:
            process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            try:
                process.terminate()
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1.0)
            except OSError:
                pass
        except OSError:
            pass
    try:
        if process.stdout is not None and not process.stdout.closed:
            process.stdout.close()
    except OSError:
        pass


class MaceAmemGymBridgeAgent(BaseAgent):
    """Expose MACE through the six methods required by AMemGym BaseAgent.

    Required config:
      bridge_command: array of executable + arguments, or
      MACE_AMEMGYM_BRIDGE_COMMAND: shell-like command string parsed with shlex.

    No shell is used. API credentials are never copied into the JSONL protocol;
    the sidecar obtains credentials from its own process environment.
    """

    def __init__(
        self,
        agent_config: Mapping[str, Any],
        output_dir: str | os.PathLike[str] | None = None,
        *,
        command: Sequence[str] | None = None,
        timeout_seconds: float | None = None,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    ) -> None:
        self._agent_config = dict(agent_config)
        self._output_dir = Path(output_dir).resolve() if output_dir is not None else None
        configured_command = command or self._agent_config.get("bridge_command")
        if configured_command is None:
            env_command = os.environ.get("MACE_AMEMGYM_BRIDGE_COMMAND", "")
            configured_command = shlex.split(env_command) if env_command else None
        if not isinstance(configured_command, (list, tuple)) or not configured_command:
            raise MaceBridgeError(
                "Set bridge_command to a non-empty argument array or "
                "MACE_AMEMGYM_BRIDGE_COMMAND to an executable command."
            )
        self._command = [str(part) for part in configured_command]
        if any(not part for part in self._command):
            raise MaceBridgeError("bridge_command contains an empty argument.")
        self._timeout = float(
            timeout_seconds
            if timeout_seconds is not None
            else self._agent_config.get("bridge_timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
        )
        if not math.isfinite(self._timeout) or self._timeout <= 0:
            raise MaceBridgeError("bridge_timeout_seconds must be finite and positive.")
        if max_message_bytes < 1024:
            raise MaceBridgeError("max_message_bytes must be at least 1024.")
        self._max_message_bytes = max_message_bytes
        self._lock = threading.Lock()
        self._stdout_buffer = bytearray()
        self._request_number = 0
        self._closed = False

        try:
            child_env = os.environ.copy()
            if self._output_dir is not None:
                child_env["MACE_AMEMGYM_STATE_ROOT"] = str(self._output_dir)
            self._process = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                shell=False,
                env=child_env,
            )
        except OSError as exc:
            raise MaceBridgeError(f"Could not start MACE sidecar: {exc}") from exc

        # If AMemGym drops the agent without an explicit close(), terminate
        # the per-profile sidecar when this adapter is collected. This finalizer
        # captures only Popen, not self, so it does not form a retention cycle.
        self._finalizer = weakref.finalize(self, _terminate_process, self._process)

        # Deliberately send only an allow-listed, non-secret configuration subset.
        llm_config = self._agent_config.get("llm_config", {})
        memory_config = self._agent_config.get("agent_config", {})
        initialization = {
            "agent_name": self._agent_config.get("name", "mace"),
            "memory_policy_sha256": self._agent_config.get("memory_policy_sha256"),
            "model": {
                key: llm_config[key]
                for key in ("llm_model", "temperature", "max_tokens", "source")
                if isinstance(llm_config, Mapping) and key in llm_config
            },
            "memory": {
                key: memory_config[key]
                for key in ("memory_mode", "retrieval_budget", "write_policy")
                if isinstance(memory_config, Mapping) and key in memory_config
            },
        }
        try:
            result = self._request("initialize", initialization)
            if result.get("ready") is not True:
                raise MaceBridgeError("Sidecar initialize response must include ready=true.")
        except Exception:
            self.close()
            raise

    def _read_response_line(self) -> bytes | None:
        """Read one protocol line with a deadline; no background thread is used."""
        stream = self._process.stdout
        if stream is None:
            raise MaceBridgeError("MACE sidecar stdout is unavailable.")
        selector = selectors.DefaultSelector()
        selector.register(stream, selectors.EVENT_READ)
        deadline = time.monotonic() + self._timeout
        try:
            while True:
                newline = self._stdout_buffer.find(b"\n")
                if newline >= 0:
                    line = bytes(self._stdout_buffer[:newline])
                    del self._stdout_buffer[: newline + 1]
                    return line
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    self._terminate()
                    raise MaceBridgeError("MACE sidecar response timed out.")
                capacity = self._max_message_bytes + 1 - len(self._stdout_buffer)
                chunk = os.read(stream.fileno(), min(65536, capacity))
                if not chunk:
                    return None
                self._stdout_buffer.extend(chunk)
                if len(self._stdout_buffer) > self._max_message_bytes:
                    self._terminate()
                    raise MaceBridgeError("Sidecar response exceeded max_message_bytes.")
        finally:
            selector.close()

    def _request(self, operation: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._closed or self._process.poll() is not None:
                raise MaceBridgeError("MACE sidecar is not running.")
            self._request_number += 1
            request_id = str(self._request_number)
            request = {
                "protocol_version": PROTOCOL_VERSION,
                "request_id": request_id,
                "operation": operation,
                "payload": dict(payload),
            }
            try:
                encoded = (
                    json.dumps(request, ensure_ascii=False, separators=(",", ":")) + "\n"
                ).encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise MaceBridgeError(f"Request is not JSON serializable: {exc}") from exc
            if len(encoded) > self._max_message_bytes:
                raise MaceBridgeError("Request exceeds max_message_bytes.")
            assert self._process.stdin is not None
            try:
                self._process.stdin.write(encoded)
                self._process.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise MaceBridgeError(f"Could not write to MACE sidecar: {exc}") from exc

            line = self._read_response_line()
            if line is None:
                raise MaceBridgeError("MACE sidecar closed stdout before replying.")
            try:
                response = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise MaceBridgeError(f"Sidecar emitted invalid JSONL: {exc}") from exc
            if not isinstance(response, dict):
                raise MaceBridgeError("Sidecar response must be a JSON object.")
            if response.get("protocol_version") != PROTOCOL_VERSION:
                raise MaceBridgeError("Sidecar protocol_version mismatch.")
            if response.get("request_id") != request_id:
                raise MaceBridgeError("Sidecar response request_id mismatch.")
            if response.get("ok") is not True:
                error = response.get("error", {})
                code = error.get("code", "sidecar_error") if isinstance(error, dict) else "sidecar_error"
                message = error.get("message", "unknown sidecar error") if isinstance(error, dict) else str(error)
                raise MaceBridgeError(f"{operation} failed [{code}]: {message}")
            result = response.get("result")
            if not isinstance(result, dict):
                raise MaceBridgeError("Successful sidecar response must contain object result.")
            return result

    @staticmethod
    def _validate_messages(messages: list[dict[str, Any]]) -> None:
        if not isinstance(messages, list):
            raise TypeError("msgs must be a list.")
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise TypeError(f"msgs[{index}] must be a dict.")
            if not isinstance(message.get("role"), str) or not isinstance(
                message.get("content"), str
            ):
                raise TypeError(f"msgs[{index}] must contain string role and content.")

    def reset(self) -> None:
        """Reset episode-local state while preserving persistent long-term memory."""
        result = self._request(
            "reset",
            {"scope": "episode_only", "preserve_long_term_memory": True},
        )
        if result.get("status") != "ok" or result.get("preserved_long_term_memory") is not True:
            raise MaceBridgeError(
                "reset must confirm status='ok' and preserved_long_term_memory=true."
            )

    def act(self, obs: str) -> str:
        if not isinstance(obs, str):
            raise TypeError("obs must be a string.")
        result = self._request("act", {"observation": obs, "mutation_allowed": True})
        output = result.get("output")
        if not isinstance(output, str):
            raise MaceBridgeError("act result.output must be a string.")
        return output

    def add_msgs(self, msgs: list) -> None:
        self._validate_messages(msgs)
        result = self._request("add_msgs", {"messages": msgs, "mutation_allowed": True})
        if result.get("ingested_count") != len(msgs):
            raise MaceBridgeError("add_msgs ingested_count does not match message count.")

    def _resolve_state_dir(self, local_dir: str) -> Path:
        if not isinstance(local_dir, (str, os.PathLike)) or not str(local_dir):
            raise TypeError("local_dir must be a non-empty path.")
        state_dir = Path(local_dir).resolve()
        if self._output_dir is not None:
            try:
                state_dir.relative_to(self._output_dir)
            except ValueError as exc:
                raise MaceBridgeError(
                    "AMemGym state paths must remain inside this agent's output directory."
                ) from exc
        return state_dir

    def load_state(self, local_dir: str) -> None:
        state_dir = self._resolve_state_dir(local_dir)
        result = self._request("load_state", {"local_dir": str(state_dir)})
        if result.get("status") != "ok" or not _is_sha256(result.get("state_sha256")):
            raise MaceBridgeError("load_state must return status='ok' and a valid state_sha256.")

    def save_state(self, local_dir: str) -> None:
        state_dir = self._resolve_state_dir(local_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        result = self._request("save_state", {"local_dir": str(state_dir)})
        digest = result.get("state_sha256")
        if not _is_sha256(digest):
            raise MaceBridgeError("save_state must return a lowercase SHA-256 state commitment.")

    def answer_question(self, question: str) -> tuple[str, dict[str, Any]]:
        if not isinstance(question, str):
            raise TypeError("question must be a string.")
        result = self._request(
            "answer_question",
            {"question": question, "mutation_allowed": False},
        )
        output = result.get("output")
        usage = result.get("usage_statistics", {})
        before = result.get("state_before_sha256")
        after = result.get("state_after_sha256")
        if (
            not isinstance(output, str)
            or not isinstance(usage, dict)
            or result.get("mutation_performed") is not False
            or not _is_sha256(before)
            or not _is_sha256(after)
            or before != after
        ):
            raise MaceBridgeError(
                "answer_question must be read-only: mutation_performed=false and "
                "matching valid state_before/state_after SHA-256 commitments are required."
            )
        return output, usage

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        if self._process.poll() is None:
            try:
                self._request("shutdown", {})
            except Exception:
                pass
        self._closed = True
        self._terminate()

    def _terminate(self) -> None:
        process = getattr(self, "_process", None)
        if process is not None:
            _terminate_process(process)
        finalizer = getattr(self, "_finalizer", None)
        if finalizer is not None and finalizer.alive:
            finalizer.detach()

    def __enter__(self) -> "MaceAmemGymBridgeAgent":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
