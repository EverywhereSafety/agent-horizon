"""Carry unconfirmed worker publications to the learner's queue poll."""

import json
import os
from pathlib import Path


class _GroupPublishStatusUncertain(RuntimeError):
    pass


def audit_root():
    return Path(os.environ.get("LONG_HORIZON_AUDIT_DIR", "outputs/episodes"))


def _receipt_dir(partition):
    return audit_root() / "unconfirmed-publications" / partition


def _receipt_path(partition, uid):
    return _receipt_dir(partition) / f"{str(uid).replace('/', '_')}.json"


def record_uncertain_publication(
    partition, uid, dispatch_version, *, include_pending=False
):
    path = _receipt_path(partition, uid)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as handle:
        json.dump(
            {
                "uid": uid,
                "dispatch_version": dispatch_version,
                "include_pending": include_pending,
            },
            handle,
        )
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def clear_uncertain_publication(partition, uid):
    _receipt_path(partition, uid).unlink(missing_ok=True)


def check_uncertain_publications(replay, kv_list):
    for partition, versions in replay.prompt_global_steps.items():
        running = replay.running_keys.get(partition, set())
        pending = replay.pending_keys.get(partition, set())
        if not (running or pending):
            continue
        for path in _receipt_dir(partition).glob("*.json"):
            try:
                payload = json.loads(path.read_text())
            except FileNotFoundError:
                # A worker may have restarted this dispatch after the poll.
                continue
            uid = payload["uid"]
            version = payload["dispatch_version"]
            include_pending = payload.get("include_pending", False)
            if uid not in running and not (include_pending and uid in pending):
                continue
            if versions.get(uid) != version:
                continue
            message = (
                f"Unconfirmed publication of {uid}; retained recovery receipt {path}"
            )
            try:
                partitions = kv_list(partition) or {}
            except Exception as exc:
                raise _GroupPublishStatusUncertain(message) from exc
            tag = partitions.get(partition, {}).get(uid, {})
            blocked = ("running", "pending") if include_pending else ("running",)
            if tag.get("status") in blocked and tag.get("global_steps") == version:
                raise _GroupPublishStatusUncertain(message)
