from dataclasses import replace

import pytest

from long_horizon_rl.branch_packing import GenerationEvent, pack_branches
from long_horizon_rl.contracts import Generation
from long_horizon_rl.diagnostics.provenance_check import check_segments


def test_shared_generation_is_trained_once_and_independent_events_are_retained():
    root = GenerationEvent(
        "episode", "root", None, "main", [10], Generation([20], [-0.5], "", 4, 5)
    )
    branch_a = GenerationEvent(
        "episode",
        "a",
        "root",
        "assistant",
        [10, 20, 30],
        Generation([40, 41], [-0.2, -0.4], "", 5, 7),
    )
    branch_b = replace(branch_a, generation_uid="b")
    branches = [["root", "a"], ["root", "b"]]
    segments, receipt = pack_branches([root, branch_a, branch_b], branches)
    assert receipt["selected_generation_uids"] == ["root", "a", "b"]
    assert receipt["retained_targets_by_role"] == {"main": 1, "assistant": 4}
    rows = [
        dict(
            input_ids=event.prompt_ids,
            output_ids=event.generation.token_ids,
            log_probs=event.generation.log_probs,
            served_version=event.generation.served_version,
            max_served_version=event.generation.max_served_version,
        )
        for event in (root, branch_a, branch_b)
    ]
    assert check_segments(rows, segments)["policy_tokens"] == 5
    limited, info = pack_branches([root, branch_a, branch_b], branches, max_paths=1)
    assert info["retained_targets_by_role"]["assistant"] == 2
    assert len(limited) == 2
    with pytest.raises(ValueError, match="ancestry"):
        pack_branches([root, branch_a], [["a"]])
    with pytest.raises(ValueError, match="conflicting"):
        pack_branches([root, replace(root, prompt_ids=[123])], [["root"]])
