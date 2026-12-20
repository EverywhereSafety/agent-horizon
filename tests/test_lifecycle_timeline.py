import json

import pytest

from long_horizon_rl.diagnostics.lifecycle_report import summarize
from long_horizon_rl.diagnostics.overlap_report import gpu_samples
from long_horizon_rl.timeline import record_event


def test_lifecycle_report_joins_attempts_drops_and_optimizer_consumption(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LONG_HORIZON_TIMELINE_DIR", str(tmp_path))
    record_event("group_dispatched", time=10, group_uid="g", partition="train")
    record_event("group_started", time=11, group_uid="g", partition="train")
    record_event("attempt_started", time=12, group_uid="g", trajectory_uid="g/0")
    record_event(
        "attempt_work",
        time=17,
        group_uid="g",
        trajectory_uid="g/0",
        timings={"tools": 2, "generation": 1, "grading": 1, "sampled_tokens": 8},
    )
    record_event(
        "attempt_finished",
        time=17,
        group_uid="g",
        trajectory_uid="g/0",
        status="episode_timeout",
        reward=0.0,
        assessment={"reward_valid": True},
    )
    record_event("group_ready", time=18, group_uid="g", selected=["g/0"])
    record_event("group_admitted", time=20, group_uid="g", partition="train")
    record_event(
        "group_dropped",
        time=20,
        group_uid="g2",
        partition="train",
        dispatch_version=2,
        step=8,
        reasons=["stale"],
    )
    record_event(
        "learner_stage_started", time=21, step=8, trigger=0, stage="update_actor"
    )
    record_event(
        "actor_consumed",
        time=22,
        step=8,
        trigger=0,
        lineage={
            "native_prompt_uids": ["g"],
            "policy_trajectories": 1,
            "policy_tokens": 5,
        },
    )
    (journal,) = tmp_path.glob("*.jsonl")
    summary = summarize(
        [json.loads(row) for row in journal.read_text().splitlines()], gpu_hours=2
    )
    assert summary["funnel"]["attempt_valid_timeout_score"] == 1
    assert summary["funnel"]["dropped_stale"] == 1
    assert summary["seconds"]["ready_to_admission"]["p50"] == 2
    assert summary["seconds"]["tools"]["p99"] == 2
    assert summary["groups"][0]["attempts"]["g/0"]["selected"]
    assert summary["updates"][0]["first_ready_to_actor_seconds"] == 3
    assert summary["throughput"]["tokens_per_gpu_hour"] == 2.5


@pytest.mark.parametrize(("header", "sample"), [("", ""), (", uuid", ", GPU-abc")])
def test_gpu_sample_csv_accepts_optional_uuid(tmp_path, header, sample):
    path = tmp_path / "gpu.csv"
    path.write_text(
        f"timestamp, index{header}, utilization.gpu [%], memory.used [MiB]\n"
        f"2026/12/18 10:43:46.261, 2{sample}, 56 %, 400 MiB\n"
        f"2026/12/18 10:43:46.263, 3{sample}, 10 %, 100 MiB\n"
    )
    assert gpu_samples(path, "UTC") == {1797590626: {2: 56, 3: 10}}
