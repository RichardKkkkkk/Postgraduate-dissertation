import argparse
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiment_utils import compute_confusion_matrix, evaluate, evaluate_with_details, save_summary_json
from summarize_seed_sweep import SUMMARY_METRIC_EXTRACTORS, build_headline_insights


class EvaluationTests(unittest.TestCase):
    def check_evaluation(self, logits, labels, criterion, task_type):
        # Only process three of four samples, in unequal batch sizes.
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2, sampler=[0, 1, 2])
        args = (nn.Identity(), loader, criterion, "cpu")
        simple = evaluate(*args, task_type=task_type)
        detailed = evaluate_with_details(*args, num_classes=logits.size(1), task_type=task_type)
        matrix = detailed.pop("confusion_matrix")
        self.assertEqual(simple, detailed)
        expected_loss = criterion(logits[:3], labels[:3]).item()
        self.assertAlmostEqual(simple["loss"], expected_loss, places=6)
        return simple, matrix

    def test_single_label_preserves_absent_class_and_matrix_orientation(self):
        logits = torch.tensor([[2., 1., 0.], [0., 1., 0.], [1., 0., 0.], [0., 2., 1.]])
        metrics, matrix = self.check_evaluation(
            logits, torch.tensor([0, 0, 0, 2]), nn.CrossEntropyLoss(), "single_label"
        )
        self.assertEqual(matrix, [[2, 1, 0], [0, 0, 0], [0, 0, 0]])
        self.assertEqual(metrics["acc"], 2 / 3)
        self.assertAlmostEqual(metrics["per_class_recall"][0], 2 / 3)

    def test_multilabel_uses_bit_accuracy_and_inclusive_threshold(self):
        logits = torch.tensor([[0., -1.], [-1., 1.], [1., -1.], [1., 1.]])
        labels = torch.tensor([[1., 0.], [1., 1.], [1., 0.], [0., 0.]])
        metrics, matrix = self.check_evaluation(logits, labels, nn.BCEWithLogitsLoss(), "multilabel")
        self.assertIsNone(matrix)
        self.assertEqual(metrics["acc"], 5 / 6)
        self.assertAlmostEqual(metrics["subset_accuracy"], 2 / 3)

    def test_invalid_predictions_cannot_wrap_into_next_matrix_row(self):
        with self.assertRaises(ValueError):
            compute_confusion_matrix([0], [2], 2)


class SelectionTests(unittest.TestCase):
    def test_raw_peaks_do_not_override_selected_epoch(self):
        history = [
            {"epoch": 1, "val_acc": .8, "val_macro_f1": .7},
            {"epoch": 2, "val_acc": .8005, "val_macro_f1": .6},
            {"epoch": 3, "val_acc": .79, "val_macro_f1": .8},
        ]
        selected = {"epoch": 1, "val_acc": .8}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.json"
            save_summary_json(argparse.Namespace(), history, path, {"best_epoch": 1}, selected)
            summary = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(summary["best_val_epoch"], 1)
        self.assertEqual(summary["best_val_acc"], .8)
        self.assertEqual(summary["peak_val_acc_epoch"], 2)
        self.assertEqual(summary["peak_val_f1_epoch"], 3)

    def test_old_summary_uses_selected_accuracy_not_legacy_f1_peak(self):
        legacy = {"best_val_acc": .79, "selected_model": {"val_acc": .8}}
        self.assertEqual(SUMMARY_METRIC_EXTRACTORS["best_val_acc"](legacy), .8)

    def test_metrics_subset_does_not_require_accuracy_headlines(self):
        self.assertEqual(build_headline_insights([], [{"macro_f1_mean": .8}], "vit_baseline"), [])
