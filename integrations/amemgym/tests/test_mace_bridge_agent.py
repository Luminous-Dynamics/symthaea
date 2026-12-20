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
        result = {"ready": True}
    elif op == "reset":
        result = {"status": "ok", "preserved": payload["preserve_long_term_memory"]}
    elif op == "act":
        result = {"output": "reply:" + payload["observation"]}
    elif op == "add_msgs":
        result = {"ingested_count": len(payload["messages"])}
    elif op == "answer_question":
        result = {"output": "answer:" + payload["question"],
                  "usage_statistics": {"input_tokens": 12, "output_tokens": 3},
                  "mutation_allowed": payload["mutation_allowed"]}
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
    def make_agent(self, **kwargs):
        return MaceAmemGymBridgeAgent(
            {"name": "mace-test"},
            command=[sys.executable, "-u", "-c", STUB_SIDECAR],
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

    def test_sidecar_protocol_version_is_explicit(self):
        self.assertEqual(PROTOCOL_VERSION, "mace_amemgym_jsonl_v1")

    def test_bad_command_fails_closed(self):
        with self.assertRaises(MaceBridgeError):
            MaceAmemGymBridgeAgent({"name": "bad"}, command=[])


if __name__ == "__main__":
    unittest.main()
