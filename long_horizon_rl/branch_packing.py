"""Pack exact generations recorded by one external harness execution."""

from collections import Counter
from dataclasses import dataclass
from typing import Optional, Sequence

from .contracts import Generation, Segment


@dataclass(frozen=True)
class GenerationEvent:
    execution_uid: str
    generation_uid: str
    parent_uid: Optional[str]
    role: str
    prompt_ids: Sequence[int]
    generation: Generation


def pack_branches(events, paths, *, max_paths=None):
    """Validate ordered root-to-leaf paths and keep each selected generation once.

    Use the exact conditioning at each call. The same IDs in independent
    generation events are separate targets. Paths are selected by new target
    coverage with stable input-order ties.
    """
    by_uid = {}
    for event in events:
        if not event.generation_uid or not event.execution_uid or not event.role:
            raise ValueError("generation, execution and role identities are required")
        event.generation.validate(len(event.generation.token_ids))
        if event.generation_uid in by_uid and by_uid[event.generation_uid] != event:
            raise ValueError("a generation identity has conflicting sampling records")
        by_uid[event.generation_uid] = event
    if len({event.execution_uid for event in by_uid.values()}) != 1:
        raise ValueError("pack one execution at a time")
    candidates = [tuple(path) for path in paths]
    if not candidates or any(not path for path in candidates):
        raise ValueError("at least one root-to-leaf path is required")
    if max_paths is not None and (type(max_paths) is not int or max_paths < 1):
        raise ValueError("max_paths must be a positive integer")
    for path in candidates:
        if len(set(path)) != len(path):
            raise ValueError("a branch path contains a cycle")
        parent = None
        for uid in path:
            if uid not in by_uid or by_uid[uid].parent_uid != parent:
                raise ValueError("branch path is not a recorded ancestry chain")
            parent = uid

    available = {uid for path in candidates for uid in path}
    kept = set()
    segments, selected = [], []
    while candidates and (max_paths is None or len(selected) < max_paths):

        def new_tokens(path):
            return sum(
                len(by_uid[uid].generation.token_ids) for uid in path if uid not in kept
            )

        index = max(range(len(candidates)), key=lambda i: new_tokens(candidates[i]))
        path = candidates.pop(index)
        if not new_tokens(path):
            break
        selected.append(path)
        for uid in path:
            if uid in kept:
                continue
            event = by_uid[uid]
            generation = event.generation
            segment = Segment(list(event.prompt_ids), turn_start=len(segments))
            segment.append(
                generation.token_ids,
                1,
                generation.log_probs,
                generation.served_version,
                generation.max_served_version,
            )
            segment.validate()
            segments.append(segment)
            kept.add(uid)

    def role_counts(identities):
        counts = Counter()
        for uid in identities:
            event = by_uid[uid]
            counts[event.role] += len(event.generation.token_ids)
        return dict(counts)

    return segments, {
        "execution_uid": next(iter(by_uid.values())).execution_uid,
        "selected_paths": selected,
        "available_targets_by_role": role_counts(available),
        "retained_targets_by_role": role_counts(kept),
        "packed_tokens": sum(len(s.prompt_ids) + len(s.response_ids) for s in segments),
        "selected_generation_uids": list(
            dict.fromkeys(uid for path in selected for uid in path)
        ),
    }
