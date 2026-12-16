# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 Luminous Dynamics
"""Read-only HTTP adapter from Lambda0's 50x78 HUMANO output to HUMANO's 40x78 API.

This module is intended to be loaded by HUMANO's shared policy server:

    python -m humano.policy.server \
      --adapter lambda0_humano_adapter:load_policy \
      --checkpoint /path/to/lambda0-humano-checkpoint

A separate Lambda0 inference server must already be running. This adapter never
publishes actuator commands and never talks to a physical robot or controller.

The sole temporal compatibility transform is an explicit prefix crop from 50
predicted action rows to HUMANO's 40-row policy interface. It does not resample,
interpolate, normalize, denormalize, clip, or reorder action coordinates.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol
from urllib.parse import urlsplit

import numpy as np
import requests
from numpy.lib.format import dtype_to_descr

LAMBDA0_ACTION_SPACE_NAME = "robot_sonic_dex3"
LAMBDA0_ACTION_SPACE_ID = 5
PROPRIO_DIM = 46
ACTION_DIM = 78
LAMBDA0_ACTION_HORIZON = 50
HUMANO_ACTION_HORIZON = 40
NORMALIZATION_CONTRACT = "quantile_q01_q99_v1"
COORDINATE_CONTRACT = "humano_g1_sonic_dex3_v1"
_SEED_UNSET = object()

STATE_PARTS: tuple[tuple[str, int], ...] = (
    ("left_leg", 6),
    ("right_leg", 6),
    ("waist", 3),
    ("left_arm", 7),
    ("left_hand", 7),
    ("right_arm", 7),
    ("right_hand", 7),
    ("projected_gravity", 3),
)


class AdapterConfigurationError(RuntimeError):
    """Raised when checkpoint or running inference-service identity is invalid."""


class PolicyProtocolError(RuntimeError):
    """Raised when the Lambda0 HTTP service violates its published protocol."""


class ResponseLike(Protocol):
    def raise_for_status(self) -> None: ...

    def json(self) -> Any: ...


class SessionLike(Protocol):
    trust_env: bool

    def get(self, url: str, *, timeout: float, allow_redirects: bool = False) -> ResponseLike: ...

    def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        timeout: float,
        allow_redirects: bool = False,
    ) -> ResponseLike: ...


@dataclass(frozen=True)
class AdapterConfig:
    checkpoint_path: Path
    bundle_root: Path
    model_config_path: Path
    normalization_dataset: str
    normalization_path: Path
    embodiment_id: int
    embodiment_evidence_ref: str
    checkpoint_revision: str
    receipt_path: Path
    base_url: str
    inference_steps: int
    base_inference_seed: int
    state_conditioning_mode: str
    state_discrete_bins: int
    timeout_seconds: float
    session_namespace: str

    @classmethod
    def from_environment(cls, checkpoint: str | Path) -> "AdapterConfig":
        model_path = Path(checkpoint).expanduser().resolve()
        if not model_path.is_dir():
            raise AdapterConfigurationError(f"Checkpoint directory does not exist: {model_path}")

        # Lambda0's server resolves data_bundle beside an ema model subdirectory.
        bundle_root = model_path.parent if model_path.name == "ema" else model_path
        config_candidates = (model_path / "config.json", bundle_root / "config.json")
        config_path = next((path for path in config_candidates if path.is_file()), None)
        if config_path is None:
            raise AdapterConfigurationError(
                "Lambda0 checkpoint config.json is missing from the model directory "
                "and its data-bundle parent."
            )
        model_config = _read_json(config_path, "Lambda0 config.json")
        state_conditioning_mode, state_discrete_bins = _validate_model_config(model_config)

        manifest_path = bundle_root / "data_bundle" / "manifest.json"
        manifest = _read_json(manifest_path, "Lambda0 data_bundle/manifest.json")
        datasets = manifest.get("datasets")
        if not isinstance(datasets, dict) or not datasets:
            raise AdapterConfigurationError("Checkpoint manifest has no dataset registry.")

        dataset_name = os.environ.get("LAMBDA0_NORMALIZATION_DATASET", "").strip()
        if not dataset_name:
            raise AdapterConfigurationError(
                "Set LAMBDA0_NORMALIZATION_DATASET to the exact dataset key in "
                "data_bundle/manifest.json; no default is inferred."
            )
        if dataset_name not in datasets:
            raise AdapterConfigurationError(
                f"Normalization dataset {dataset_name!r} is not registered in the checkpoint manifest."
            )

        normalization_value = os.environ.get("LAMBDA0_NORMALIZATION_PATH", "").strip()
        normalization_path = (
            Path(normalization_value).expanduser().resolve()
            if normalization_value
            else (bundle_root / "data_bundle" / "stats" / f"{dataset_name}.json").resolve()
        )
        stats = _read_json(normalization_path, "Lambda0 normalization JSON")
        _validate_normalization(stats, dataset_name)

        embodiment_text = os.environ.get("LAMBDA0_EMBODIMENT_ID", "").strip()
        evidence_ref = os.environ.get("LAMBDA0_EMBODIMENT_EVIDENCE_REF", "").strip()
        if not embodiment_text:
            raise AdapterConfigurationError(
                "Set LAMBDA0_EMBODIMENT_ID explicitly. The published checkpoint config "
                "does not expose a verified HUMANO embodiment-ID mapping."
            )
        if not evidence_ref:
            raise AdapterConfigurationError(
                "Set LAMBDA0_EMBODIMENT_EVIDENCE_REF to the exact training/configuration "
                "source that establishes the checkpoint's embodiment-ID mapping."
            )
        checkpoint_revision = os.environ.get("LAMBDA0_CHECKPOINT_REVISION", "").strip()
        if not re.fullmatch(r"[0-9a-fA-F]{40}", checkpoint_revision):
            raise AdapterConfigurationError(
                "Set LAMBDA0_CHECKPOINT_REVISION to the exact 40-character source revision "
                "used to obtain this checkpoint."
            )
        receipt_value = os.environ.get("LAMBDA0_ADAPTER_RECEIPT_PATH", "").strip()
        if not receipt_value:
            raise AdapterConfigurationError(
                "Set LAMBDA0_ADAPTER_RECEIPT_PATH to a new, run-specific path for the "
                "immutable adapter identity receipt."
            )
        receipt_path = Path(receipt_value).expanduser().resolve()
        if receipt_path.exists():
            raise AdapterConfigurationError(
                f"Adapter receipt already exists; choose a new run-specific path: {receipt_path}"
            )
        try:
            embodiment_id = int(embodiment_text, 10)
        except ValueError as exc:
            raise AdapterConfigurationError("LAMBDA0_EMBODIMENT_ID must be an integer.") from exc
        num_domains = model_config.get("num_domains")
        if isinstance(num_domains, bool) or not isinstance(num_domains, int) or num_domains <= 0:
            raise AdapterConfigurationError("Checkpoint num_domains must be a positive integer.")
        if not 0 <= embodiment_id < num_domains:
            raise AdapterConfigurationError(
                f"Embodiment ID {embodiment_id} is outside checkpoint domain range [0,{num_domains})."
            )

        try:
            inference_steps = int(os.environ.get("LAMBDA0_INFERENCE_STEPS", "10"), 10)
            base_inference_seed = int(os.environ.get("LAMBDA0_BASE_INFERENCE_SEED", ""), 10)
            timeout_seconds = float(os.environ.get("LAMBDA0_TIMEOUT_SECONDS", "30"))
        except ValueError as exc:
            raise AdapterConfigurationError(
                "Set a non-negative LAMBDA0_BASE_INFERENCE_SEED and valid inference/timeout configuration."
            ) from exc
        if inference_steps <= 0:
            raise AdapterConfigurationError("LAMBDA0_INFERENCE_STEPS must be positive.")
        if base_inference_seed < 0:
            raise AdapterConfigurationError("LAMBDA0_BASE_INFERENCE_SEED must be non-negative.")
        if not np.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise AdapterConfigurationError("LAMBDA0_TIMEOUT_SECONDS must be positive and finite.")

        base_url = os.environ.get("LAMBDA0_BASE_URL", "http://127.0.0.1:8010").strip().rstrip("/")
        parsed_url = urlsplit(base_url)
        if (
            parsed_url.scheme != "http"
            or parsed_url.hostname not in {"127.0.0.1", "localhost"}
            or parsed_url.username is not None
            or parsed_url.password is not None
            or parsed_url.path not in ("", "/")
            or parsed_url.query
            or parsed_url.fragment
        ):
            raise AdapterConfigurationError(
                "The first HUMANO integration is restricted to a plain loopback Lambda0 URL; "
                "non-loopback endpoints require a separately reviewed transport/security profile."
            )
        session_namespace = os.environ.get("LAMBDA0_SESSION_NAMESPACE", "humano-lambda0").strip()
        if not session_namespace:
            raise AdapterConfigurationError("LAMBDA0_SESSION_NAMESPACE must not be empty.")

        return cls(
            checkpoint_path=model_path,
            bundle_root=bundle_root,
            model_config_path=config_path,
            normalization_dataset=dataset_name,
            normalization_path=normalization_path,
            embodiment_id=embodiment_id,
            embodiment_evidence_ref=evidence_ref,
            checkpoint_revision=checkpoint_revision.lower(),
            receipt_path=receipt_path,
            base_url=base_url,
            inference_steps=inference_steps,
            base_inference_seed=base_inference_seed,
            state_conditioning_mode=state_conditioning_mode,
            state_discrete_bins=state_discrete_bins,
            timeout_seconds=timeout_seconds,
            session_namespace=session_namespace,
        )


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise AdapterConfigurationError(f"{label} is missing: {path}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AdapterConfigurationError(f"Cannot read {label}: {path}") from exc
    if not isinstance(payload, dict):
        raise AdapterConfigurationError(f"{label} must contain a JSON object.")
    return payload


def _validate_model_config(config: Mapping[str, Any]) -> tuple[str, int]:
    # Defaults are pinned to OpenLambda's Lambda0Config source contract.
    state_mode_value = config.get("state_conditioning_mode", "discrete_vlm")
    if not isinstance(state_mode_value, str):
        raise AdapterConfigurationError("Checkpoint state_conditioning_mode must be a string.")
    state_mode = state_mode_value.strip().lower()
    if state_mode not in {"discrete_vlm", "continuous_action_expert"}:
        raise AdapterConfigurationError(
            f"Unsupported checkpoint state_conditioning_mode {state_mode_value!r}."
        )
    bins_value = config.get("state_discrete_bins", 256)
    if isinstance(bins_value, bool) or not isinstance(bins_value, int) or bins_value < 2:
        raise AdapterConfigurationError("Checkpoint state_discrete_bins must be an integer >= 2.")
    if config.get("use_proprio", True) is not True:
        raise AdapterConfigurationError("Lambda0 HUMANO adapter requires use_proprio=true.")
    if config.get("model_type") != "lambda0":
        raise AdapterConfigurationError("Checkpoint model_type must be 'lambda0'.")
    if config.get("num_actions") != LAMBDA0_ACTION_HORIZON:
        raise AdapterConfigurationError(
            f"Expected Lambda0's documented {LAMBDA0_ACTION_HORIZON}-row action horizon."
        )
    specs = config.get("action_space_specs")
    if not isinstance(specs, list):
        raise AdapterConfigurationError("Checkpoint has no action_space_specs list.")
    matching = [
        spec for spec in specs
        if isinstance(spec, dict) and spec.get("name") == LAMBDA0_ACTION_SPACE_NAME
    ]
    if len(matching) != 1:
        raise AdapterConfigurationError(
            f"Checkpoint must contain exactly one {LAMBDA0_ACTION_SPACE_NAME!r} contract."
        )
    spec = matching[0]
    expected = {
        "id": LAMBDA0_ACTION_SPACE_ID,
        "action_dim": ACTION_DIM,
        "proprio_dim": PROPRIO_DIM,
    }
    for field, value in expected.items():
        if spec.get(field) != value:
            raise AdapterConfigurationError(
                f"Checkpoint {LAMBDA0_ACTION_SPACE_NAME} {field} must be {value}, "
                f"got {spec.get(field)!r}."
            )
    expected_blocks = [
        {"name": "sonic_motion", "start": 0, "end": 64},
        {"name": "left_dex3", "start": 64, "end": 71},
        {"name": "right_dex3", "start": 71, "end": 78},
    ]
    if spec.get("blocks") != expected_blocks:
        raise AdapterConfigurationError(
            "Checkpoint robot_sonic_dex3 action block ordering differs from the HUMANO mapping."
        )
    duplicate_ids = [
        item for item in specs
        if isinstance(item, dict) and item.get("id") == LAMBDA0_ACTION_SPACE_ID
    ]
    if len(duplicate_ids) != 1:
        raise AdapterConfigurationError("Checkpoint action-space ID 5 is not unique.")
    return state_mode, bins_value


def _validate_normalization(stats: Mapping[str, Any], dataset_name: str) -> None:
    if stats.get("dataset_name") != dataset_name:
        raise AdapterConfigurationError("Normalization dataset_name does not match the selected dataset.")
    if stats.get("coordinate_contract") != COORDINATE_CONTRACT:
        raise AdapterConfigurationError(
            f"Normalization coordinate_contract must be {COORDINATE_CONTRACT!r}."
        )
    if stats.get("action_space") != LAMBDA0_ACTION_SPACE_NAME:
        raise AdapterConfigurationError("Normalization action_space is not robot_sonic_dex3.")
    if stats.get("normalization_contract") != NORMALIZATION_CONTRACT:
        raise AdapterConfigurationError(
            f"Normalization contract must be {NORMALIZATION_CONTRACT!r}."
        )
    for group, width in (("action", ACTION_DIM), ("proprio", PROPRIO_DIM)):
        values = stats.get(group)
        if not isinstance(values, dict):
            raise AdapterConfigurationError(f"Normalization file has no {group!r} statistics.")
        for key in ("location", "scale"):
            vector = values.get(key)
            if not isinstance(vector, list) or len(vector) != width:
                raise AdapterConfigurationError(
                    f"Normalization {group}.{key} must contain exactly {width} values."
                )
            try:
                numeric = np.asarray(vector, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise AdapterConfigurationError(f"Normalization {group}.{key} is not numeric.") from exc
            if not np.isfinite(numeric).all():
                raise AdapterConfigurationError(f"Normalization {group}.{key} contains non-finite values.")
        scale = np.asarray(values["scale"], dtype=np.float64)
        if np.any(scale <= 0):
            raise AdapterConfigurationError(f"Normalization {group}.scale must be strictly positive.")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_weight_tree(checkpoint_path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Hash every recognized weight file and a canonical path/size/hash manifest."""
    suffixes = {".safetensors", ".bin", ".pt", ".pth"}
    files = sorted(
        path for path in checkpoint_path.rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    )
    if not files:
        raise AdapterConfigurationError(
            f"No model weight files (.safetensors/.bin/.pt/.pth) found under {checkpoint_path}."
        )
    manifest: list[dict[str, Any]] = []
    for path in files:
        with path.open("rb") as stream:
            prefix = stream.read(80)
        if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise AdapterConfigurationError(
                f"Weight path is an unhydrated Git LFS pointer, not model bytes: {path}"
            )
        manifest.append({
            "path": path.relative_to(checkpoint_path).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _file_sha256(path),
        })
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    tree_digest = hashlib.sha256(canonical).hexdigest()
    return f"sha256:{tree_digest}", manifest


def _write_identity_receipt(
    config: AdapterConfig,
    *,
    weight_digest: str,
    weight_files: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create a non-overwriting, mode-0600 receipt for this adapter process."""
    source_path = Path(__file__).resolve()
    payload = {
        "schema": "symthaea.lambda0-humano-adapter-receipt.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_boundary": "policy_inference_adapter_identity_only_no_benchmark_result",
        "checkpoint_path": str(config.checkpoint_path),
        "checkpoint_revision": config.checkpoint_revision,
        "weight_tree_digest": weight_digest,
        "weight_files": weight_files,
        "model_config_sha256": _file_sha256(config.model_config_path),
        "manifest_sha256": _file_sha256(config.bundle_root / "data_bundle" / "manifest.json"),
        "normalization_dataset": config.normalization_dataset,
        "normalization_path": str(config.normalization_path),
        "normalization_sha256": _file_sha256(config.normalization_path),
        "embodiment_id": config.embodiment_id,
        "embodiment_evidence_ref": config.embodiment_evidence_ref,
        "action_space": LAMBDA0_ACTION_SPACE_NAME,
        "action_space_id": LAMBDA0_ACTION_SPACE_ID,
        "proprio_dim": PROPRIO_DIM,
        "action_dim": ACTION_DIM,
        "model_action_horizon": LAMBDA0_ACTION_HORIZON,
        "humano_action_horizon": HUMANO_ACTION_HORIZON,
        "temporal_compatibility_transform": "prefix_crop_v1_first_40_of_50_no_resampling",
        "inference_steps": config.inference_steps,
        "base_inference_seed": config.base_inference_seed,
        "state_conditioning_mode": config.state_conditioning_mode,
        "state_discrete_bins": config.state_discrete_bins,
        "rtc_enabled": False,
        "lambda0_base_url": config.base_url,
        "adapter_source_sha256": _file_sha256(source_path),
    }
    config.receipt_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8")
    try:
        descriptor = os.open(config.receipt_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise AdapterConfigurationError(
            f"Adapter receipt appeared after configuration validation: {config.receipt_path}"
        ) from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        try:
            config.receipt_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return payload


def _numpy_envelope(array: np.ndarray) -> dict[str, Any]:
    contiguous = np.ascontiguousarray(array)
    return {
        "__numpy__": base64.b64encode(contiguous.tobytes()).decode("ascii"),
        "dtype": dtype_to_descr(contiguous.dtype),
        "shape": list(contiguous.shape),
    }


def _state_vector(state: Mapping[str, Any]) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for key, width in STATE_PARTS:
        if key not in state:
            raise PolicyProtocolError(f"HUMANO observation is missing state.{key}.")
        try:
            value = np.asarray(state[key], dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise PolicyProtocolError(f"HUMANO state.{key} is not numeric.") from exc
        if value.shape != (width,) or not np.isfinite(value).all():
            raise PolicyProtocolError(
                f"HUMANO state.{key} must be a finite vector with shape ({width},), got {value.shape}."
            )
        chunks.append(value)
    result = np.concatenate(chunks).astype(np.float32, copy=False)
    if result.shape != (PROPRIO_DIM,) or not np.isfinite(result).all():
        raise PolicyProtocolError("Constructed Lambda0 proprioception is not a finite 46D vector.")
    return result


class Lambda0HumanoPolicy:
    """HUMANO Policy implementation backed by an already-running Lambda0 server."""

    def __init__(self, config: AdapterConfig, session: SessionLike | None = None):
        self.config = config
        self._session: SessionLike = session if session is not None else requests.Session()
        # Do not silently inherit workstation proxy settings for a local inference RPC.
        self._session.trust_env = False
        self._episode_index = -1
        self._step_index = 0
        self._episode_seed_state: int | None | object = _SEED_UNSET
        self._validate_server_identity()
        self.weight_tree_digest, self.weight_files = _hash_weight_tree(config.checkpoint_path)
        self.identity_receipt = _write_identity_receipt(
            config, weight_digest=self.weight_tree_digest, weight_files=self.weight_files
        )

    @classmethod
    def from_environment(
        cls,
        checkpoint: str | Path,
        session: SessionLike | None = None,
    ) -> "Lambda0HumanoPolicy":
        return cls(AdapterConfig.from_environment(checkpoint), session=session)

    def _validate_server_identity(self) -> None:
        try:
            response = self._session.get(
                f"{self.config.base_url}/health",
                timeout=self.config.timeout_seconds,
                allow_redirects=False,
            )
            response.raise_for_status()
            health = response.json()
        except (requests.RequestException, ValueError, TypeError) as exc:
            raise AdapterConfigurationError(
                f"Lambda0 health check failed at {self.config.base_url}/health."
            ) from exc
        if not isinstance(health, dict) or health.get("status") != "ok":
            raise AdapterConfigurationError("Lambda0 health response is not a valid ready response.")

        checks = {
            "model_path": str(self.config.checkpoint_path),
            "normalization_dataset": self.config.normalization_dataset,
            "normalization_action_space_id": LAMBDA0_ACTION_SPACE_ID,
            "default_action_space_id": LAMBDA0_ACTION_SPACE_ID,
            "default_embodiment_id": self.config.embodiment_id,
            "inference_steps": self.config.inference_steps,
            "inference_seed": self.config.base_inference_seed,
            "state_conditioning_mode": self.config.state_conditioning_mode,
            "state_discrete_bins": self.config.state_discrete_bins,
            "rtc_enabled": False,
        }
        for field, expected in checks.items():
            if health.get(field) != expected:
                raise AdapterConfigurationError(
                    f"Lambda0 /health {field} mismatch: expected {expected!r}, "
                    f"got {health.get(field)!r}."
                )

    def reset(self) -> None:
        """Start a fresh, uniquely identified model session for the next episode."""
        self._episode_index += 1
        self._step_index = 0
        self._episode_seed_state = _SEED_UNSET

    def predict(self, observation: dict[str, Any]) -> np.ndarray:
        if not isinstance(observation, dict):
            raise PolicyProtocolError("HUMANO policy observation must be a dictionary.")
        image_map = observation.get("image")
        state_map = observation.get("state")
        instruction = observation.get("instruction")
        if not isinstance(image_map, dict) or "ego_view" not in image_map:
            raise PolicyProtocolError("HUMANO observation must contain image.ego_view.")
        if not isinstance(state_map, dict):
            raise PolicyProtocolError("HUMANO observation must contain a named state dictionary.")
        if not isinstance(instruction, str) or not instruction.strip():
            raise PolicyProtocolError("HUMANO instruction must be a non-empty string.")

        image = np.asarray(image_map["ego_view"])
        if image.shape != (360, 640, 3) or image.dtype != np.uint8:
            raise PolicyProtocolError(
                "HUMANO ego_view must be uint8 RGB with shape (360, 640, 3); "
                f"got {image.dtype} {image.shape}."
            )
        if not np.isfinite(image).all():
            raise PolicyProtocolError("HUMANO ego_view contains non-finite values.")
        proprio = _state_vector(state_map)
        if "inference_seed" in observation:
            seed_value = observation["inference_seed"]
            if isinstance(seed_value, bool) or not isinstance(seed_value, int) or seed_value < 0:
                raise PolicyProtocolError("HUMANO inference_seed must be a non-negative integer.")
            episode_seed: int | None = seed_value
        else:
            episode_seed = None
        if self._episode_seed_state is _SEED_UNSET:
            self._episode_seed_state = episode_seed
        elif self._episode_seed_state != episode_seed:
            raise PolicyProtocolError("HUMANO inference_seed changed within one episode.")
        seed_suffix = (
            f":humano-seed-{episode_seed}" if episode_seed is not None else ":humano-seed-unspecified"
        )

        payload: dict[str, Any] = {
            "image0": _numpy_envelope(image),
            "proprio": proprio.tolist(),
            "language_instruction": instruction,
            "embodiment_id": self.config.embodiment_id,
            "action_space_id": LAMBDA0_ACTION_SPACE_ID,
            "steps": self.config.inference_steps,
            "history": {
                "session_id": f"{self.config.session_namespace}:{self._episode_index}{seed_suffix}",
                "step_index": self._step_index,
            },
        }
        try:
            response = self._session.post(
                f"{self.config.base_url}/act",
                json=payload,
                timeout=self.config.timeout_seconds,
                allow_redirects=False,
            )
            response.raise_for_status()
            result = response.json()
        except (requests.RequestException, ValueError, TypeError) as exc:
            raise PolicyProtocolError("Lambda0 action request failed; no fallback action is emitted.") from exc
        if not isinstance(result, dict):
            raise PolicyProtocolError("Lambda0 response must be a JSON object.")
        if result.get("action_space_id") != LAMBDA0_ACTION_SPACE_ID:
            raise PolicyProtocolError(
                "Lambda0 response action_space_id does not match robot_sonic_dex3 (5)."
            )
        try:
            action = np.asarray(result.get("action"), dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise PolicyProtocolError("Lambda0 action is not a numeric array.") from exc
        if action.shape != (LAMBDA0_ACTION_HORIZON, ACTION_DIM):
            raise PolicyProtocolError(
                f"Lambda0 action must have shape ({LAMBDA0_ACTION_HORIZON}, {ACTION_DIM}); "
                f"got {action.shape}."
            )
        if not np.isfinite(action).all():
            raise PolicyProtocolError("Lambda0 action contains non-finite values.")

        # Explicit, versioned compatibility boundary: use the earliest 40 predicted
        # rows required by HUMANO. No resampling/reordering/coordinate conversion.
        humano_action = action[:HUMANO_ACTION_HORIZON].copy()
        self._step_index += 1
        if humano_action.shape != (HUMANO_ACTION_HORIZON, ACTION_DIM):
            raise PolicyProtocolError("Internal horizon conversion produced an invalid shape.")
        return humano_action


def load_policy(checkpoint: str) -> Lambda0HumanoPolicy:
    """Factory required by the HUMANO policy server."""
    return Lambda0HumanoPolicy.from_environment(checkpoint)
