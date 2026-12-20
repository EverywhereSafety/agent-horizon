"""Opt-in, process-local event journals for joining rollout and learner timings."""

import json
import logging
import os
import socket
import time
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)


def timeline_enabled():
    return bool(os.environ.get("LONG_HORIZON_TIMELINE_DIR"))


def record_event(event, **fields):
    directory = os.environ.get("LONG_HORIZON_TIMELINE_DIR")
    if not directory:
        return
    path = Path(directory) / f"{socket.gethostname()}-{os.getpid()}.jsonl"
    try:
        line = json.dumps(
            {"event": event, "time": time.time(), **fields}, allow_nan=False
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except (OSError, TypeError, ValueError):
        logger.exception("Failed to record lifecycle event %s", event)


@contextmanager
def measure(timings, phase):
    if timings is None:
        yield
        return
    started = time.monotonic()
    try:
        yield
    finally:
        timings[phase] = timings.get(phase, 0.0) + time.monotonic() - started
