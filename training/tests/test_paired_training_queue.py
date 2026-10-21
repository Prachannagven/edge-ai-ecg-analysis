"""Exercise queue ordering and recovery without running GPU training."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("paired_queue", Path(__file__).resolve().parents[1] / "run_paired_training.py")
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def artifacts(output, config):
    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    for epoch in range(1, config["training"]["epochs"] + 1):
        (output / "checkpoints" / f"epoch_{epoch:03d}.pt").write_bytes(b"fixture")
    for name in ("COMPLETE", "last.pt", "validation_tradeoffs.csv", "best_by_tpr.json"):
        (output / name).write_text("fixture")
    (output / "history.json").write_text(json.dumps([{"epoch": epoch} for epoch in range(1, config["training"]["epochs"] + 1)]))
    (output / "run.json").write_text(json.dumps(config))


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.configs = {}
        for folder, leads in zip(queue.EXPERIMENTS, (["II", "I"], ["II", "V1"])):
            directory = self.root / folder / "trial-1"
            directory.mkdir(parents=True)
            config = {"leads": leads, "training": {"epochs": 2}, "labels": ["AFIB"], "output_dir": "runs/test"}
            (directory / "config.json").write_text(json.dumps(config))
            self.configs[folder] = config

    def invoke(self):
        with patch.object(queue, "ROOT", self.root), patch.object(sys, "argv", ["queue", "--python", sys.executable]):
            return queue.main()

    def finish(self, command, directory, log):
        folder = directory.parent.name
        artifacts(log.parent, self.configs[folder])

    def test_runs_both_in_order(self):
        with patch.object(queue, "run_training", side_effect=self.finish) as run:
            self.assertEqual(self.invoke(), 0)
            self.assertEqual([call.args[1].parent.name for call in run.call_args_list], list(queue.EXPERIMENTS))

    def test_failure_does_not_start_second(self):
        with patch.object(queue, "run_training", side_effect=RuntimeError("training failed")) as run:
            with self.assertRaisesRegex(RuntimeError, "training failed"):
                self.invoke()
            self.assertEqual(run.call_count, 1)

    def test_restart_skips_completed_first_experiment(self):
        folder = queue.EXPERIMENTS[0]
        artifacts(self.root / folder / "trial-1/runs/test", self.configs[folder])
        with patch.object(queue, "run_training", side_effect=self.finish) as run:
            self.invoke()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[1].parent.name, queue.EXPERIMENTS[1])

    def test_missing_epoch_checkpoint_prevents_advancing(self):
        def incomplete(command, directory, log):
            self.finish(command, directory, log)
            (log.parent / "checkpoints/epoch_001.pt").unlink()
        with patch.object(queue, "run_training", side_effect=incomplete) as run:
            with self.assertRaisesRegex(RuntimeError, "epoch_001.pt"):
                self.invoke()
            self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
