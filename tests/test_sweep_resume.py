import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from result_paths import build_run_artifact_paths, resolve_run_artifact_paths
from run_seed_sweep import build_train_command, can_reuse_run, parse_args, train_options
from summarize_seed_sweep import collect_run_rows


class ResumeTests(unittest.TestCase):
    model = "vit_baseline"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch("sys.argv", ["sweep", "--seeds", "42", "--experiment-name", "new"]):
            self.args = parse_args()
        self.args.results_dir = Path(tmp.name) / "results"
        self.args.checkpoint_dir = Path(tmp.name) / "checkpoints"
        options = train_options(self.args, self.model, 42)
        self.paths = build_run_artifact_paths(
            self.args.results_dir, self.args.checkpoint_dir, self.model, options["run_name"], "new"
        )
        self.paths["metrics_dir"].mkdir(parents=True)
        self.paths["checkpoint_dir"].mkdir(parents=True)
        self.payload = {
            "config": dict(options, data_dir="data"),
            "test_evaluation_protocol": "selected_checkpoint_only",
            "early_stopping": {"best_epoch": 1},
            "final_epoch": {"epoch": 2},
            "selected_model": {
                "epoch": 1, "val_acc": .8, "test_acc": .75, "test_loss": .5,
                "model_name": self.model, "checkpoint_path": str(self.paths["checkpoint_path"]),
            },
        }
        self.config = {
            "outputs": {"run_name": options["run_name"]},
            "dataset": {"name": "cifar10"},
            "training": {"lr": options["lr"]},
        }

    def save_run(self):
        self.paths["config_path"].write_text(json.dumps(self.config), encoding="utf-8")
        self.paths["summary_path"].write_text(json.dumps(self.payload), encoding="utf-8")
        self.paths["metrics_path"].write_text("epoch,val_acc\n1,0.8\n2,0.7\n", encoding="utf-8")
        self.paths["checkpoint_path"].write_bytes(b"checkpoint")

    def test_command_and_reuse_resolve_the_same_model_defaults(self):
        self.assertFalse(can_reuse_run(self.args, self.model, 42))
        self.save_run()
        self.assertTrue(can_reuse_run(self.args, self.model, 42))
        command = build_train_command(self.args, self.model, 42)
        self.assertEqual(float(command[command.index("--lr") + 1]), .0003)
        self.args.lr = .001
        with self.assertRaisesRegex(ValueError, "lr"):
            can_reuse_run(self.args, self.model, 42)

    def test_incomplete_run_must_not_be_skipped_or_overwritten(self):
        self.paths["summary_path"].write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            can_reuse_run(self.args, self.model, 42)

    def test_corrupt_or_legacy_summary_cannot_be_reused(self):
        for field, key, value in [
            ("early_stopping", "best_epoch", 2), ("selected_model", "val_acc", .5),
            ("config", "split_seed", 43), ("final_epoch", "epoch", 3),
        ]:
            with self.subTest(key=key), patch.dict(self.payload[field], {key: value}):
                self.save_run()
                with self.assertRaises(ValueError):
                    can_reuse_run(self.args, self.model, 42)
        self.payload.pop("test_evaluation_protocol")
        self.save_run()
        with self.assertRaisesRegex(ValueError, "test_evaluation_protocol"):
            can_reuse_run(self.args, self.model, 42)

    def test_explicit_experiment_never_uses_legacy_root(self):
        legacy = self.args.results_dir / "metrics"
        legacy.mkdir()
        (legacy / "run_metrics.csv").write_text("epoch", encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            resolve_run_artifact_paths(self.args.results_dir, "run", "new")
        self.assertEqual(resolve_run_artifact_paths(self.args.results_dir, "run")["metrics_dir"], legacy)

    def test_duplicate_seeds_cannot_inflate_sample_size(self):
        self.args.seeds = [42, 42]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            collect_run_rows(self.args)
