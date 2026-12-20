import json
import sys
import tempfile
import unittest
from pathlib import Path

from integrations.amemgym.mace_bridge_agent import (
    MaceAmemGymBridgeAgent,
    MaceBridgeError,
    PROTOCOL_VERSION,
)


STUB_SIDECAR = r'''
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    op = request["operation"]
    payload = request["payload"]
    if op == "initialize":
        assert "api_key" not in payload.get("model", {})
        assert "base_url" not in payload.get("model", {})
        result = {"ready": True}
    elif op == "reset":
        assert payload["scope"] == "episode_only"
        assert payload["preserve_long_term_memory"] is True
        result = {"status": "ok", "preserved_long_term_memory": True}
    elif op == "act":
        result = {"output": "reply:" + payload["observation"]}
    elif op == "add_msgs":
        result = {"ingested_count": len(payload["messages"])}
    elif op == "answer_question":
        assert payload["mutation_allowed"] is False
        result = {"output": "answer:" + payload["question"],
                  "usage_statistics": {"input_tokens": 12, "output_tokens": 3},
                  "mutation_performed": False,
                  "state_before_sha256": "b" * 64,
                  "state_after_sha256": "b" * 64}
    elif op in ("load_state", "save_state"):
        result = {"status": "ok", "state_sha256": "a" * 64}
    elif op == "shutdown":
        result = {"closed": True}
    else:
        print(json.dumps({"protocol_version": "wrong", "request_id": request["request_id"],
                          "ok": True, "result": {}}), flush=True)
        continue
    print(json.dumps({"protocol_version": request["protocol_version"],
                      "request_id": request["request_id"], "ok": True, "result": result}), flush=True)
'''


class MaceAmemGymBridgeTests(unittest.TestCase):
    def make_agent(self, *, stub=STUB_SIDECAR, **kwargs):
        return MaceAmemGymBridgeAgent(
            {"name": "mace-test",
             "llm_config": {"api_key": "must-not-cross-the-bridge",
                            "base_url": "https://secret.invalid",
                            "llm_model": "test-model", "temperature": 0.0}},
            command=[sys.executable, "-u", "-c", stub],
            timeout_seconds=2.0,
            **kwargs,
        )

    def test_initialize_reset_and_act_preserve_long_term_memory(self):
        with self.make_agent() as agent:
            agent.reset()
            self.assertEqual(agent.act("[Current Time: 2026-01] hello"), "reply:[Current Time: 2026-01] hello")

    def test_add_messages_requires_and_preserves_role_content(self):
        with self.make_agent() as agent:
            messages = [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "response"},
            ]
            self.assertIsNone(agent.add_msgs(messages))
            with self.assertRaises(TypeError):
                agent.add_msgs([{"role": "user"}])

    def test_answer_question_is_read_only_and_returns_usage(self):
        with self.make_agent() as agent:
            output, usage = agent.answer_question("what changed?")
            self.assertEqual(output, "answer:what changed?")
            self.assertEqual(usage, {"input_tokens": 12, "output_tokens": 3})

    def test_save_and_load_state_use_harness_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            state_dir = Path(directory) / "period_00"
            with self.make_agent() as agent:
                agent.save_state(str(state_dir))
                self.assertTrue(state_dir.exists())
                agent.load_state(str(state_dir))


    def test_answer_question_rejects_mutation_or_changed_state(self):
        mutating_stub = STUB_SIDECAR.replace(
            '"mutation_performed": False',
            '"mutation_performed": True',
        )
        with self.make_agent(stub=mutating_stub) as agent:
            with self.assertRaises(MaceBridgeError):
                agent.answer_question("do not mutate memory")

        changed_state_stub = STUB_SIDECAR.replace(
            '"state_after_sha256": "b" * 64',
            '"state_after_sha256": "c" * 64',
        )
        with self.make_agent(stub=changed_state_stub) as agent:
            with self.assertRaises(MaceBridgeError):
                agent.answer_question("state must remain unchanged")

    def test_sidecar_protocol_version_is_explicit(self):
        self.assertEqual(PROTOCOL_VERSION, "mace_amemgym_jsonl_v1")

    def test_state_paths_cannot_escape_agent_output_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "profile"
            root.mkdir()
            outside = Path(directory) / "other"
            with self.make_agent(output_dir=root) as agent:
                with self.assertRaises(MaceBridgeError):
                    agent.load_state(str(outside))

    def test_close_terminates_sidecar(self):
        agent = self.make_agent()
        process = agent._process
        agent.close()
        self.assertIsNotNone(process.poll())

    def test_bad_command_fails_closed(self):
        with self.assertRaises(MaceBridgeError):
            MaceAmemGymBridgeAgent({"name": "bad"}, command=[])


if __name__ == "__main__":
    unittest.main()
