"""Compare learner input rows to the committed rollout cache and raw audit."""

import json
import math
from pathlib import Path

import transfer_queue as tq
from verl.utils.tensordict_utils import get_non_tensor_data

from long_horizon_rl.contracts import Segment
from long_horizon_rl.diagnostics.provenance_check import check_segments, read_audit_rows


def verify_queue_batch(batch):
    tags = {
        key: tag
        for key, tag in zip(batch.keys, batch.tags)
        if not tag.get("is_padding")
    }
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
    rows = zip(*(data[name].unbind() for name in names))
    checked = {}
    for key, extra, (prompt, response, mask, probs) in zip(keys, extras, rows):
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
                {segment.turn_start: segment for segment in segments},
            )
        cached_uid, assessment, summary, segments = checked[audit]
        prefix = uid + "/turn-"
        identity = extra["segment_uid"]
        if uid != cached_uid or not identity.startswith(prefix):
            raise ValueError(f"queue trajectory identity changed for {key}")
        segment = segments[int(identity[len(prefix) :])]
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
