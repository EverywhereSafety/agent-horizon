"""Compare learner input rows to the committed rollout cache and raw audit."""

import json
import math
from collections import defaultdict
from pathlib import Path

import transfer_queue as tq
from verl.utils.tensordict_utils import get_non_tensor_data

from long_horizon_rl.contracts import Segment
from long_horizon_rl.diagnostics.provenance_check import check_segments, read_audit_rows


def verify_queue_batch(batch):
    if len(batch.keys) != len(batch.tags):
        raise ValueError("queue provenance keys and tags are unaligned")
    tags = {}
    for key, tag in zip(batch.keys, batch.tags):
        if tag.get("is_padding"):
            continue
        if key in tags:
            raise ValueError(f"duplicate queue key {key}")
        tags[key] = tag
    keys = list(tags)
    if not keys:
        return
    names = ("prompts", "responses", "response_mask", "rollout_log_probs")
    data = tq.kv_batch_get(
        keys=keys,
        partition_id=batch.partition_id,
        select_fields=[*names, "extra_fields"],
    )
    extras = get_non_tensor_data(data, "extra_fields", None)
    if hasattr(extras, "tolist"):
        extras = extras.tolist()
    if extras is None or len(extras) != len(keys):
        raise ValueError("missing queue rollout provenance")
    columns = [data[name].unbind() for name in names]
    if any(len(column) != len(keys) for column in columns):
        raise ValueError("missing queue rollout tensors")
    checked = {}
    seen = defaultdict(set)
    sessions = defaultdict(dict)
    for key, extra, (prompt, response, mask, probs) in zip(keys, extras, zip(*columns)):
        uid = extra["trajectory_uid"]
        audit = Path(extra["audit_path"])
        if audit not in checked:
            cache = json.loads(audit.with_suffix(".replay.json").read_text())
            result = cache["result"]
            assessment = result.get("timeout_assessment")
            offset = assessment["committed_audit_offset"] if assessment else None
            segments = [Segment(**item) for item in result["segments"]]
            with audit.open() as handle:
                check_segments(read_audit_rows(handle, offset), segments)
            checked[audit] = (
                result["trajectory_uid"],
                assessment,
                cache["summary"],
                {
                    segment.turn_start: segment
                    for segment in segments
                    if any(segment.response_mask)
                },
            )
        cached_uid, assessment, summary, segments = checked[audit]
        prefix = uid + "/turn-"
        identity = extra["segment_uid"]
        if uid != cached_uid or not identity.startswith(prefix):
            raise ValueError(f"queue trajectory identity changed for {key}")
        turn = int(identity[len(prefix) :])
        if turn not in segments or turn in seen[audit]:
            raise ValueError(f"unexpected or duplicate queue segment {identity}")
        seen[audit].add(turn)
        segment = segments[turn]
        group, session, _ = key.rsplit("_", 2)
        group_path = audit.with_name(f"{group}.group.json")
        if sessions[group_path].setdefault(int(session), uid) != uid:
            raise ValueError(f"queue session identity changed for {key}")
        actual_probs = probs.tolist()
        if (
            prompt.tolist() != segment.prompt_ids
            or response.tolist() != segment.response_ids
            or mask.tolist() != segment.response_mask
            or len(actual_probs) != len(segment.rollout_log_probs)
            or any(
                not math.isfinite(a) or abs(a - b) > 1e-6
                for a, b in zip(actual_probs, segment.rollout_log_probs)
            )
            or extra["generation_version_ranges"] != segment.generation_version_ranges
            or extra.get("timeout_assessment") != assessment
            or extra["min_global_steps"] != summary["min_served_version"]
            or extra["max_global_steps"] != summary["max_served_version"]
            or tags[key].get("min_global_steps") != summary["min_served_version"]
            or tags[key].get("max_global_steps") != summary["max_served_version"]
        ):
            raise ValueError(f"queue rollout provenance changed for {key}")

    for audit, (_, _, _, segments) in checked.items():
        if seen[audit] != segments.keys():
            raise ValueError(f"missing queue segments for {audit}")
    for group_path, found in sessions.items():
        if group_path.exists():
            selected = json.loads(group_path.read_text())["selected_trajectories"]
            if found != dict(enumerate(selected)):
                raise ValueError(f"missing or changed queue sessions for {group_path}")
