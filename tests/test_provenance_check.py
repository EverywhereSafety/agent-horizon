import unittest
from copy import deepcopy
from long_horizon_rl.contracts import Segment
from long_horizon_rl.diagnostics.provenance_check import check_segments


class ProvenanceCheck(unittest.TestCase):
    def fixture(self):
        first = Segment([1, 2])
        first.append([3], 1, [-0.2], 4, 5)
        first.append([8, 9], 0, [0.0, 0.0], -1)
        first.append([6], 1, [-0.3], 5, 5)
        cleared = Segment([7], turn_start=2)
        cleared.append([10], 1, [-0.4], 5, 6)
        rows = [
            dict(
                input_ids=p,
                output_ids=[t],
                log_probs=[v],
                served_version=a,
                max_served_version=b,
            )
            for p, t, v, a, b in [
                ([1, 2], 3, -0.2, 4, 5),
                ([1, 2, 3, 8, 9], 6, -0.3, 5, 5),
                ([7], 10, -0.4, 5, 6),
            ]
        ]
        return rows, [first, cleared]

    def test_tools_and_clear_preserve_conditions(self):
        rows, segments = self.fixture()
        self.assertEqual(check_segments(iter(rows), segments)["policy_tokens"], 3)

    def test_reject_rewritten_history(self):
        rows, segments = self.fixture()
        rows[1]["input_ids"][-1] = 99
        with self.assertRaisesRegex(ValueError, "conditioning"):
            check_segments(rows, segments)

    def test_reject_synthetic_policy_token(self):
        rows, segments = self.fixture()
        segments[0].response_mask[1] = 1
        with self.assertRaisesRegex(ValueError, "coverage"):
            check_segments(rows, segments)

    def test_reject_probability_or_version_rewrite(self):
        for field, value in [("log_probs", [-0.7]), ("max_served_version", 8)]:
            rows, segments = self.fixture()
            rows[0][field] = value
            with self.assertRaises(ValueError):
                check_segments(rows, deepcopy(segments))


def test_queue_provenance_checks_actual_rows_and_admission_tags(tmp_path, monkeypatch):
    from dataclasses import asdict
    import importlib.util
    import json
    from pathlib import Path
    import sys
    from types import ModuleType, SimpleNamespace

    import pytest
    import torch

    segment = Segment([10])
    segment.append([20], 1, [-0.25], 3, 4)
    segment.append([21], 0, [0.0], -1)
    row = {
        "input_ids": [10],
        "output_ids": [20],
        "log_probs": [-0.25],
        "served_version": 3,
        "max_served_version": 4,
    }
    audit = tmp_path / "trajectory.jsonl"
    audit.write_text(json.dumps(row) + "\n")
    cache = {
        "result": {"trajectory_uid": "g/0", "segments": [asdict(segment)]},
        "summary": {"min_served_version": 3, "max_served_version": 4},
    }
    audit.with_suffix(".replay.json").write_text(json.dumps(cache))
    fields = {
        "prompts": torch.tensor([[10]]),
        "responses": torch.tensor([[20, 21]]),
        "response_mask": torch.tensor([[1, 0]]),
        "rollout_log_probs": torch.tensor([[-0.25, 0.0]]),
        "extra_fields": [
            {
                "trajectory_uid": "g/0",
                "segment_uid": "g/0/turn-0",
                "audit_path": str(audit),
                "min_global_steps": 3,
                "max_global_steps": 4,
                "generation_version_ranges": segment.generation_version_ranges,
            }
        ],
    }
    queue = ModuleType("transfer_queue")
    queue.kv_batch_get = lambda **kwargs: fields
    utils = ModuleType("verl.utils.tensordict_utils")
    utils.get_non_tensor_data = lambda data, key, default: data.get(key, default)
    monkeypatch.setitem(sys.modules, queue.__name__, queue)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    path = (
        Path(__file__).resolve().parents[1]
        / "long_horizon_rl/adapters/verify_queue_v1.py"
    )
    spec = importlib.util.spec_from_file_location("test_queue_provenance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tag = {"min_global_steps": 3, "max_global_steps": 4}
    batch = SimpleNamespace(keys=["g_0_0"], tags=[tag], partition_id="train")
    module.verify_queue_batch(batch)
    fields["response_mask"][0, 1] = 1
    with pytest.raises(ValueError, match="provenance changed"):
        module.verify_queue_batch(batch)
    fields["response_mask"][0, 1] = 0
    tag["max_global_steps"] = 5
    with pytest.raises(ValueError, match="provenance changed"):
        module.verify_queue_batch(batch)
    tag["max_global_steps"] = 4
    second = deepcopy(segment)
    second.turn_start = 1
    cache["result"]["segments"].append(asdict(second))
    audit.with_suffix(".replay.json").write_text(json.dumps(cache))
    audit.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="missing queue segments"):
        module.verify_queue_batch(batch)
    for name, tensor in list(fields.items()):
        if torch.is_tensor(tensor):
            fields[name] = torch.cat([tensor, tensor])
    fields["extra_fields"] *= 2
    with pytest.raises(ValueError, match="duplicate queue segment"):
        module.verify_queue_batch(
            SimpleNamespace(
                keys=["g_0_0", "g_0_1"], tags=[tag, tag], partition_id="train"
            )
        )
