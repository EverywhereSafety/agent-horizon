import tempfile
import unittest
from pathlib import Path
from long_horizon_rl.checkpoint_retention import prune_checkpoints


class RetentionTests(unittest.TestCase):
    def save(self, root, step, *, queue=True):
        path = root / f"global_step_{step}"
        (path / "actor").mkdir(parents=True)
        (path / "actor" / "model.pt").write_text("weights")
        (path / "data.pt").write_text("state")
        if queue:
            (path / "transfer_queue").mkdir()
            (path / "transfer_queue" / "controller_state.pkl").write_text("queue")
        (root / "latest_checkpointed_iteration.txt").write_text(str(step))
        return path

    def test_restart_scan_preserves_latest_two_and_partial_saves(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            required = ("actor", "transfer_queue")
            one = self.save(root, 1)
            prune_checkpoints(root, 1, None, required=required)
            two = self.save(root, 2)
            prune_checkpoints(root, 2, None, required=required)
            (two / "transfer_queue" / "controller_state.pkl").unlink()
            three = self.save(root, 3)
            self.assertEqual(prune_checkpoints(root, 3, 2, required=required), [])
            self.assertTrue(one.exists())
            self.assertTrue(two.exists())
            self.assertTrue((three / "checkpoint_complete.json").is_file())
            self.save(root, 4)
            self.assertEqual(prune_checkpoints(root, 4, 2, required=required), [1])
            self.assertTrue(two.exists())

    def test_legacy_unverified_and_sync_checkpoints(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old = self.save(root, 1, queue=False)
            latest = self.save(root, 2, queue=False)
            self.assertEqual(prune_checkpoints(root, 2, 1), [])
            self.assertTrue(old.exists())
            self.assertTrue((latest / "checkpoint_complete.json").is_file())

    def test_uncommitted_save_never_removes_previous(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for step in (1, 2):
                path = root / f"global_step_{step}"
                (path / "actor").mkdir(parents=True)
                (path / "data.pt").write_text("state")
            (root / "latest_checkpointed_iteration.txt").write_text("1")
            with self.assertRaises(ValueError):
                prune_checkpoints(root, 2, 1)
            self.assertTrue((root / "global_step_1").exists())
