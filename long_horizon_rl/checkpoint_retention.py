"""Persistent retention through veRL's post-save callback."""

import json
import logging
import os
import re
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)
_COMPLETION = "checkpoint_complete.json"
_COMPONENTS = {"actor", "critic", "transfer_queue"}


def _inventory(path, required):
    data = path / "data.pt"
    if not data.is_file() or data.is_symlink() or data.stat().st_size == 0:
        raise ValueError("checkpoint has no dataloader state")
    files = {"data.pt": data.stat().st_size}
    for component in required:
        directory = path / component
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError(f"checkpoint has no {component} state")
        entries = {
            str(file.relative_to(path)): file.stat().st_size
            for file in directory.rglob("*")
            if file.is_file() and not file.is_symlink()
        }
        if not any(entries.values()):
            raise ValueError(f"checkpoint has no {component} files")
        files.update(entries)
    return files


def _is_complete(path, step, required):
    try:
        marker = json.loads((path / _COMPLETION).read_text())
        components = set(marker["components"])
        if marker["step"] != step or not set(required) <= components <= _COMPONENTS:
            return False
        # Check every originally committed component, including optional ones
        # used when that checkpoint was produced.
        saved = _inventory(path, marker["components"])
        return saved == marker["files"]
    except (OSError, ValueError, KeyError, TypeError):
        return False


def prune_checkpoints(root, saved_step, keep, *, required=("actor",)):
    """Commit the just-saved inventory, and prune older verified checkpoints.

    Older saves without an inventory are left on disk. The next save can rotate
    verified backups even when a failed or legacy save is present.
    """
    if keep is not None and (type(keep) is not int or keep < 1):
        raise ValueError("checkpoint retention must keep at least one complete save")
    root = Path(root)
    current = root / f"global_step_{saved_step}"
    pointer = root / "latest_checkpointed_iteration.txt"
    if not pointer.is_file() or pointer.read_text().strip() != str(saved_step):
        raise ValueError(
            "latest checkpoint pointer must commit the new step before pruning"
        )
    if current.is_symlink():
        raise ValueError("checkpoint directory must not be a symlink")
    try:
        files = _inventory(current, required)
    except ValueError:
        if keep is None:
            return []
        raise
    marker = current / _COMPLETION
    tmp = marker.with_suffix(".tmp")
    with tmp.open("w") as handle:
        json.dump(
            {"step": saved_step, "components": list(required), "files": files}, handle
        )
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(marker)
    if keep is None:
        return []

    candidates = []
    for path in root.iterdir():
        match = re.fullmatch(r"global_step_(\d+)", path.name)
        if not match or path.is_symlink() or not path.is_dir():
            continue
        step = int(match[1])
        if step <= saved_step and _is_complete(path, step, required):
            candidates.append((step, path))
    removed = []
    for step, path in sorted(candidates, reverse=True)[keep:]:
        shutil.rmtree(path)
        removed.append(step)
        logger.info(
            "Removed superseded checkpoint %s after committing step %s",
            path,
            saved_step,
        )
    return removed
