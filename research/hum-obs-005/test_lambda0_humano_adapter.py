# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 Luminous Dynamics
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import requests

from lambda0_humano_adapter import (
    ACTION_DIM,
    COORDINATE_CONTRACT,
    HUMANO_ACTION_HORIZON,
    LAMBDA0_ACTION_HORIZON,
    LAMBDA0_ACTION_SPACE_ID,
    PROPRIO_DIM,
    AdapterConfigurationError,
    AdapterConfig,
    Lambda0HumanoPolicy,
    PolicyProtocolError,
)


class FakeResponse:
    def __init__(self, payload, status_error=None):
        self.payload = payload
        self.status_error = status_error

    def raise_for_status(self):
        if self.status_error:
            raise self.status_error

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, health, action=None):
        self.trust_env = True
        self.health = health
        self.action = action
        self.get_calls = []
        self.post_calls = []
        self.get_error = None
        self.post_error = None

    def get(self, url, *, timeout, allow_redirects=False):
        self.get_calls.append((url, timeout))
        if self.get_error:
            raise self.get_error
        return FakeResponse(self.health)

    def post(self, url, *, json, timeout, allow_redirects=False):
        self.post_calls.append((url, json, timeout))
        if self.post_error:
            raise self.post_error
        return FakeResponse(self.action)


def make_checkpoint(root: Path):
    checkpoint = root / "basic"
    bundle = checkpoint / "data_bundle"
    (bundle / "stats").mkdir(parents=True)
    config = {
        "model_type": "lambda0",
        "num_actions": LAMBDA0_ACTION_HORIZON,
        "num_domains": 30,
        "action_space_specs": [
            {
                "id": LAMBDA0_ACTION_SPACE_ID,
                "name": "robot_sonic_dex3",
                "action_dim": ACTION_DIM,
                "proprio_dim": PROPRIO_DIM,
                "blocks": [
                    {"name": "sonic_motion", "start": 0, "end": 64},
                    {"name": "left_dex3", "start": 64, "end": 71},
                    {"name": "right_dex3", "start": 71, "end": 78},
                ],
            }
        ],
    }
    manifest = {"datasets": {"humano_basic_example": {"train": [0], "validation": [1]}}}
    vector_action = [0.0] * ACTION_DIM
    vector_proprio = [0.0] * PROPRIO_DIM
    stats = {
        "dataset_name": "humano_basic_example",
        "coordinate_contract": COORDINATE_CONTRACT,
        "action_space": "robot_sonic_dex3",
        "normalization_contract": "quantile_q01_q99_v1",
        "action": {"location": vector_action, "scale": [1.0] * ACTION_DIM},
        "proprio": {"location": vector_proprio, "scale": [1.0] * PROPRIO_DIM},
    }
    (checkpoint / "config.json").write_text(json.dumps(config))
    (checkpoint / "model.safetensors").write_bytes(b"test-weight-bytes")
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    stats_path = bundle / "stats" / "humano_basic_example.json"
    stats_path.write_text(json.dumps(stats))
    return checkpoint, stats_path


def make_health(checkpoint: Path, *, dataset="humano_basic_example", embodiment_id=4, inference_steps=10):
    return {
        "status": "ok",
        "model_path": str(checkpoint.resolve()),
        "normalization_dataset": dataset,
        "normalization_action_space_id": 5,
        "default_action_space_id": 5,
        "default_embodiment_id": embodiment_id,
        "inference_steps": inference_steps,
        "inference_seed": 0,
        "state_conditioning_mode": "discrete_vlm",
        "state_discrete_bins": 256,
        "rtc_enabled": False,
    }


def make_observation(inference_seed=None):
    state = {
        "left_leg": np.zeros(6, dtype=np.float32),
        "right_leg": np.ones(6, dtype=np.float32),
        "waist": np.zeros(3, dtype=np.float32),
        "left_arm": np.ones(7, dtype=np.float32),
        "left_hand": np.zeros(7, dtype=np.float32),
        "right_arm": np.ones(7, dtype=np.float32) * 2,
        "right_hand": np.zeros(7, dtype=np.float32),
        "projected_gravity": np.asarray([0.0, 0.0, -1.0], dtype=np.float32),
    }
    observation = {
        "image": {"ego_view": np.zeros((360, 640, 3), dtype=np.uint8)},
        "state": state,
        "instruction": "Pick up the box and place it on the shelf.",
    }
    if inference_seed is not None:
        observation["inference_seed"] = inference_seed
    return observation


class AdapterTests(unittest.TestCase):
    def _new_policy(self, temp, *, action=None, health_delta=None, env_extra=None):
        checkpoint, stats_path = make_checkpoint(Path(temp))
        base_env = {
            "LAMBDA0_NORMALIZATION_DATASET": "humano_basic_example",
            "LAMBDA0_NORMALIZATION_PATH": str(stats_path),
            "LAMBDA0_EMBODIMENT_ID": "4",
            "LAMBDA0_EMBODIMENT_EVIDENCE_REF": "https://github.com/example/training-config/blob/abcdef1234/config.json",
            "LAMBDA0_CHECKPOINT_REVISION": "a" * 40,
            "LAMBDA0_BASE_INFERENCE_SEED": "0",
            "LAMBDA0_ADAPTER_RECEIPT_PATH": str(Path(temp) / "run" / "adapter-receipt.json"),
            "LAMBDA0_BASE_URL": "http://127.0.0.1:8010",
        }
        if env_extra:
            base_env.update(env_extra)
        health = make_health(checkpoint)
        if health_delta:
            health.update(health_delta)
        values = {key: value for key, value in base_env.items()}
        patcher = patch.dict(os.environ, values)
        patcher.start()
        self.addCleanup(patcher.stop)
        fake = FakeSession(health, action)
        policy = Lambda0HumanoPolicy.from_environment(checkpoint, session=fake)
        return policy, fake, checkpoint

    def test_predict_builds_46d_input_and_crops_only_temporal_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            action = np.arange(
                LAMBDA0_ACTION_HORIZON * ACTION_DIM, dtype=np.float32
            ).reshape(LAMBDA0_ACTION_HORIZON, ACTION_DIM)
            policy, fake, _ = self._new_policy(
                temp, action={"action_space_id": 5, "action": action.tolist()}
            )
            result = policy.predict(make_observation())
            self.assertEqual(result.shape, (HUMANO_ACTION_HORIZON, ACTION_DIM))
            np.testing.assert_array_equal(result, action[:HUMANO_ACTION_HORIZON])
            self.assertFalse(fake.trust_env)
            receipt_path = Path(temp) / "run" / "adapter-receipt.json"
            receipt = json.loads(receipt_path.read_text())
            self.assertEqual(receipt["schema"], "symthaea.lambda0-humano-adapter-receipt.v1")
            self.assertTrue(receipt["weight_tree_digest"].startswith("sha256:"))
            self.assertEqual(
                receipt["temporal_compatibility_transform"],
                "prefix_crop_v1_first_40_of_50_no_resampling",
            )
            _, payload, _ = fake.post_calls[0]
            self.assertEqual(payload["action_space_id"], 5)
            self.assertEqual(payload["embodiment_id"], 4)
            self.assertEqual(len(payload["proprio"]), PROPRIO_DIM)
            self.assertEqual(payload["proprio"][0], 0.0)
            self.assertEqual(payload["proprio"][6], 1.0)
            self.assertEqual(payload["proprio"][-1], -1.0)
            self.assertEqual(payload["history"]["step_index"], 0)
            self.assertEqual(payload["steps"], 10)
            image = payload["image0"]
            self.assertEqual(image["shape"], [360, 640, 3])
            self.assertEqual(image["dtype"], "|u1")

    def test_reset_starts_new_session_and_step_counter(self):
        with tempfile.TemporaryDirectory() as temp:
            action = np.zeros((50, 78), dtype=np.float32)
            policy, fake, _ = self._new_policy(
                temp, action={"action_space_id": 5, "action": action.tolist()}
            )
            policy.reset()
            policy.predict(make_observation())
            policy.predict(make_observation())
            first = fake.post_calls[0][1]["history"]
            second = fake.post_calls[1][1]["history"]
            self.assertEqual(first["step_index"], 0)
            self.assertEqual(second["step_index"], 1)
            self.assertIn(":0:humano-seed-unspecified", first["session_id"])
            policy.reset()
            policy.predict(make_observation())
            third = fake.post_calls[2][1]["history"]
            self.assertEqual(third["step_index"], 0)
            self.assertIn(":1:humano-seed-unspecified", third["session_id"])

    def test_action_values_are_not_clipped_or_normalized(self):
        with tempfile.TemporaryDirectory() as temp:
            action = np.zeros((50, 78), dtype=np.float32)
            action[:, 0] = 1.7
            action[:, 64] = -0.25
            policy, _, _ = self._new_policy(
                temp, action={"action_space_id": 5, "action": action.tolist()}
            )
            result = policy.predict(make_observation())
            self.assertAlmostEqual(float(result[0, 0]), 1.7, places=6)
            self.assertAlmostEqual(float(result[0, 64]), -0.25, places=6)

    def test_wrong_response_action_space_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            action = np.zeros((50, 78), dtype=np.float32)
            policy, _, _ = self._new_policy(
                temp, action={"action_space_id": 2, "action": action.tolist()}
            )
            with self.assertRaises(PolicyProtocolError):
                policy.predict(make_observation())

    def test_wrong_action_horizon_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            action = np.zeros((40, 78), dtype=np.float32)
            policy, _, _ = self._new_policy(
                temp, action={"action_space_id": 5, "action": action.tolist()}
            )
            with self.assertRaises(PolicyProtocolError):
                policy.predict(make_observation())

    def test_nonfinite_action_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            action = np.zeros((50, 78), dtype=np.float32)
            action[3, 2] = np.nan
            policy, _, _ = self._new_policy(
                temp, action={"action_space_id": 5, "action": action.tolist()}
            )
            with self.assertRaises(PolicyProtocolError):
                policy.predict(make_observation())

    def test_missing_embodiment_evidence_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, stats_path = make_checkpoint(Path(temp))
            env = {
                "LAMBDA0_NORMALIZATION_DATASET": "humano_basic_example",
                "LAMBDA0_NORMALIZATION_PATH": str(stats_path),
                "LAMBDA0_EMBODIMENT_ID": "4",
                "LAMBDA0_CHECKPOINT_REVISION": "a" * 40,
                "LAMBDA0_BASE_INFERENCE_SEED": "0",
                "LAMBDA0_ADAPTER_RECEIPT_PATH": str(Path(temp) / "receipt.json"),
            }
            with patch.dict(os.environ, env, clear=False):
                os.environ.pop("LAMBDA0_EMBODIMENT_EVIDENCE_REF", None)
                with self.assertRaises(AdapterConfigurationError):
                    AdapterConfig.from_environment(checkpoint)

    def test_missing_embodiment_id_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, stats_path = make_checkpoint(Path(temp))
            env = {
                "LAMBDA0_NORMALIZATION_DATASET": "humano_basic_example",
                "LAMBDA0_NORMALIZATION_PATH": str(stats_path),
                "LAMBDA0_EMBODIMENT_EVIDENCE_REF": "https://example.org/training-config",
                "LAMBDA0_CHECKPOINT_REVISION": "a" * 40,
                "LAMBDA0_BASE_INFERENCE_SEED": "0",
                "LAMBDA0_ADAPTER_RECEIPT_PATH": str(Path(temp) / "receipt.json"),
            }
            with patch.dict(os.environ, env, clear=False):
                os.environ.pop("LAMBDA0_EMBODIMENT_ID", None)
                with self.assertRaises(AdapterConfigurationError):
                    AdapterConfig.from_environment(checkpoint)

    def test_health_checkpoint_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, stats_path = make_checkpoint(Path(temp))
            env = {
                "LAMBDA0_NORMALIZATION_DATASET": "humano_basic_example",
                "LAMBDA0_NORMALIZATION_PATH": str(stats_path),
                "LAMBDA0_EMBODIMENT_ID": "4",
                "LAMBDA0_EMBODIMENT_EVIDENCE_REF": "https://example.org/training-config",
                "LAMBDA0_CHECKPOINT_REVISION": "a" * 40,
                "LAMBDA0_BASE_INFERENCE_SEED": "0",
                "LAMBDA0_ADAPTER_RECEIPT_PATH": str(Path(temp) / "receipt.json"),
            }
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaises(AdapterConfigurationError):
                    Lambda0HumanoPolicy.from_environment(
                        checkpoint,
                        session=FakeSession(make_health(checkpoint, embodiment_id=3)),
                    )

    def test_wrong_server_state_conditioning_mode_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(AdapterConfigurationError):
                self._new_policy(temp, health_delta={"state_conditioning_mode": "continuous_action_expert"})

    def test_wrong_server_state_discrete_bins_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(AdapterConfigurationError):
                self._new_policy(temp, health_delta={"state_discrete_bins": 128})

    def test_checkpoint_disabling_proprio_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, stats_path = make_checkpoint(Path(temp))
            config_path = checkpoint / "config.json"
            config = json.loads(config_path.read_text())
            config["use_proprio"] = False
            config_path.write_text(json.dumps(config))
            env = {
                "LAMBDA0_NORMALIZATION_DATASET": "humano_basic_example",
                "LAMBDA0_NORMALIZATION_PATH": str(stats_path),
                "LAMBDA0_EMBODIMENT_ID": "4",
                "LAMBDA0_EMBODIMENT_EVIDENCE_REF": "https://example.org/training-config",
                "LAMBDA0_CHECKPOINT_REVISION": "a" * 40,
                "LAMBDA0_BASE_INFERENCE_SEED": "0",
                "LAMBDA0_ADAPTER_RECEIPT_PATH": str(Path(temp) / "receipt.json"),
            }
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaises(AdapterConfigurationError):
                    AdapterConfig.from_environment(checkpoint)

    def test_base_inference_seed_is_checked_against_service_health(self):

        with tempfile.TemporaryDirectory() as temp:
            checkpoint, stats_path = make_checkpoint(Path(temp))
            env = {
                "LAMBDA0_NORMALIZATION_DATASET": "humano_basic_example",
                "LAMBDA0_NORMALIZATION_PATH": str(stats_path),
                "LAMBDA0_EMBODIMENT_ID": "4",
                "LAMBDA0_EMBODIMENT_EVIDENCE_REF": "https://example.org/training-config",
                "LAMBDA0_CHECKPOINT_REVISION": "a" * 40,
                "LAMBDA0_BASE_INFERENCE_SEED": "0",
                "LAMBDA0_ADAPTER_RECEIPT_PATH": str(Path(temp) / "receipt.json"),
            }
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaises(AdapterConfigurationError):
                    Lambda0HumanoPolicy.from_environment(
                        checkpoint,
                        session=FakeSession(make_health(checkpoint) | {"inference_seed": 7}),
                    )

    def test_humano_seed_is_bound_into_lambda0_session_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            action = np.zeros((50, 78), dtype=np.float32)
            policy, fake, _ = self._new_policy(
                temp, action={"action_space_id": 5, "action": action.tolist()}
            )
            policy.reset()
            policy.predict(make_observation(inference_seed=91))
            history = fake.post_calls[0][1]["history"]
            self.assertIn("humano-seed-91", history["session_id"])
            with self.assertRaises(PolicyProtocolError):
                policy.predict(make_observation(inference_seed=92))

    def test_invalid_humano_seed_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            action = np.zeros((50, 78), dtype=np.float32)
            policy, _, _ = self._new_policy(
                temp, action={"action_space_id": 5, "action": action.tolist()}
            )
            with self.assertRaises(PolicyProtocolError):
                policy.predict(make_observation(inference_seed=True))

    def test_non_loopback_service_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, stats_path = make_checkpoint(Path(temp))
            env = {
                "LAMBDA0_NORMALIZATION_DATASET": "humano_basic_example",
                "LAMBDA0_NORMALIZATION_PATH": str(stats_path),
                "LAMBDA0_EMBODIMENT_ID": "4",
                "LAMBDA0_EMBODIMENT_EVIDENCE_REF": "https://example.org/training-config",
                "LAMBDA0_CHECKPOINT_REVISION": "a" * 40,
                "LAMBDA0_BASE_INFERENCE_SEED": "0",
                "LAMBDA0_ADAPTER_RECEIPT_PATH": str(Path(temp) / "receipt.json"),
                "LAMBDA0_BASE_URL": "http://192.0.2.1:8010",
            }
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaises(AdapterConfigurationError):
                    AdapterConfig.from_environment(checkpoint)

    def test_server_http_failure_emits_no_fallback_action(self):
        with tempfile.TemporaryDirectory() as temp:
            action = np.zeros((50, 78), dtype=np.float32)
            policy, fake, _ = self._new_policy(
                temp, action={"action_space_id": 5, "action": action.tolist()}
            )
            fake.post_error = requests.Timeout("timed out")
            with self.assertRaises(PolicyProtocolError):
                policy.predict(make_observation())

    def test_checkpoint_action_contract_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, stats_path = make_checkpoint(Path(temp))
            config_path = checkpoint / "config.json"
            config = json.loads(config_path.read_text())
            config["action_space_specs"][0]["action_dim"] = 76
            config_path.write_text(json.dumps(config))
            env = {
                "LAMBDA0_NORMALIZATION_DATASET": "humano_basic_example",
                "LAMBDA0_NORMALIZATION_PATH": str(stats_path),
                "LAMBDA0_EMBODIMENT_ID": "4",
                "LAMBDA0_EMBODIMENT_EVIDENCE_REF": "https://example.org/training-config",
                "LAMBDA0_CHECKPOINT_REVISION": "a" * 40,
                "LAMBDA0_BASE_INFERENCE_SEED": "0",
                "LAMBDA0_ADAPTER_RECEIPT_PATH": str(Path(temp) / "receipt.json"),
            }
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaises(AdapterConfigurationError):
                    AdapterConfig.from_environment(checkpoint)

    def test_missing_coordinate_contract_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, stats_path = make_checkpoint(Path(temp))
            stats = json.loads(stats_path.read_text())
            stats.pop("coordinate_contract")
            stats_path.write_text(json.dumps(stats))
            env = {
                "LAMBDA0_NORMALIZATION_DATASET": "humano_basic_example",
                "LAMBDA0_NORMALIZATION_PATH": str(stats_path),
                "LAMBDA0_EMBODIMENT_ID": "4",
                "LAMBDA0_EMBODIMENT_EVIDENCE_REF": "https://example.org/training-config",
                "LAMBDA0_CHECKPOINT_REVISION": "a" * 40,
                "LAMBDA0_BASE_INFERENCE_SEED": "0",
                "LAMBDA0_ADAPTER_RECEIPT_PATH": str(Path(temp) / "receipt.json"),
            }
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaises(AdapterConfigurationError):
                    AdapterConfig.from_environment(checkpoint)

    def test_wrong_coordinate_contract_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, stats_path = make_checkpoint(Path(temp))
            stats = json.loads(stats_path.read_text())
            stats["coordinate_contract"] = "different_46d_78d_contract"
            stats_path.write_text(json.dumps(stats))
            env = {
                "LAMBDA0_NORMALIZATION_DATASET": "humano_basic_example",
                "LAMBDA0_NORMALIZATION_PATH": str(stats_path),
                "LAMBDA0_EMBODIMENT_ID": "4",
                "LAMBDA0_EMBODIMENT_EVIDENCE_REF": "https://example.org/training-config",
                "LAMBDA0_CHECKPOINT_REVISION": "a" * 40,
                "LAMBDA0_BASE_INFERENCE_SEED": "0",
                "LAMBDA0_ADAPTER_RECEIPT_PATH": str(Path(temp) / "receipt.json"),
            }
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaises(AdapterConfigurationError):
                    AdapterConfig.from_environment(checkpoint)

    def test_existing_receipt_path_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, stats_path = make_checkpoint(Path(temp))
            receipt = Path(temp) / "receipt.json"
            receipt.write_text("stale")
            env = {
                "LAMBDA0_NORMALIZATION_DATASET": "humano_basic_example",
                "LAMBDA0_NORMALIZATION_PATH": str(stats_path),
                "LAMBDA0_EMBODIMENT_ID": "4",
                "LAMBDA0_EMBODIMENT_EVIDENCE_REF": "https://example.org/training-config",
                "LAMBDA0_CHECKPOINT_REVISION": "a" * 40,
                "LAMBDA0_BASE_INFERENCE_SEED": "0",
                "LAMBDA0_ADAPTER_RECEIPT_PATH": str(receipt),
            }
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaises(AdapterConfigurationError):
                    AdapterConfig.from_environment(checkpoint)

    def test_unhydrated_lfs_pointer_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, _ = make_checkpoint(Path(temp))
            (checkpoint / "model.safetensors").write_text(
                "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n"
            )
            from lambda0_humano_adapter import _hash_weight_tree
            with self.assertRaises(AdapterConfigurationError):
                _hash_weight_tree(checkpoint)


if __name__ == "__main__":
    unittest.main(verbosity=2)
