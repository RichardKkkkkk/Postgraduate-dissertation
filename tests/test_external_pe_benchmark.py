import pickle
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor

from datasets.external_pe_data import EXTERNAL_DATASETS, PCamH5, stratified_eurosat_split
from models.registry import EXPERIMENT_REGISTRY, SUPPORTED_DATASETS
from run_external_pe_benchmark import MODELS, build_command, expected_summaries


class ExternalPEBenchmarkTests(unittest.TestCase):
    def test_eurosat_split_is_disjoint_and_fixed(self):
        counts = (3000, 3000, 3000, 2500, 2500, 2000, 2500, 3000, 2500, 3000)
        labels = np.repeat(np.arange(len(counts)), counts)
        a = stratified_eurosat_split(labels, 42)
        self.assertEqual(a, stratified_eurosat_split(labels, 42))
        self.assertNotEqual(a, stratified_eurosat_split(labels, 43))
        self.assertEqual(tuple(map(len, a)), (18900, 2700, 5400))
        self.assertEqual(sorted(sum(a, [])), list(range(len(labels))))
        for group, ratio in zip(a, (.7, .1, .2)):
            np.testing.assert_array_equal(np.bincount(labels[group]), np.array(counts) * ratio)

    def test_pcam_hdf5_can_be_loaded_after_spawn_serialisation(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "pcam"
            folder.mkdir()
            prefix = folder / "camelyonpatch_level_2_split_test"
            with h5py.File(f"{prefix}_x.h5", "w") as handle:
                handle["x"] = np.full((2, 96, 96, 3), 128, dtype=np.uint8)
            with h5py.File(f"{prefix}_y.h5", "w") as handle:
                handle["y"] = np.array([0, 1]).reshape(-1, 1, 1, 1)
            data = PCamH5(root, "test", ToTensor())
            self.assertEqual(data[1][1], 1)
            copy = pickle.loads(pickle.dumps(data))
            self.assertIsNone(copy._images)
            images, labels = next(iter(DataLoader(copy, batch_size=2)))
            self.assertEqual(tuple(images.shape), (2, 3, 96, 96))
            self.assertEqual(labels.tolist(), [0, 1])
            copy._images.close()
            data._images.close()

    def test_registry_defines_the_same_patch_grid_for_all_models(self):
        for dataset, (_, classes, _) in EXTERNAL_DATASETS.items():
            self.assertIn(dataset, SUPPORTED_DATASETS)
            args = Namespace(dataset=dataset, image_size=None, embedding_dropout=0.0,
                             attention_dropout=0.0, projection_dropout=0.0, mlp_dropout=0.0)
            for name in MODELS:
                with self.subTest(dataset=dataset, model=name):
                    model, config = EXPERIMENT_REGISTRY[name].build_model(args)
                    self.assertEqual((config["img_size"], config["patch_size"]), (64, 8))
                    self.assertEqual(model.patch_embed.num_patches, 64)
                    self.assertEqual(model.head.out_features, classes)
                    if dataset == "pcam":
                        with torch.inference_mode():
                            self.assertEqual(tuple(model.eval()(torch.zeros(1, 3, 64, 64)).shape), (1, 2))

    def test_sweep_keeps_smoke_and_formal_dirs_separate(self):
        for name in EXTERNAL_DATASETS:
            smoke = expected_summaries(name, True)
            formal = expected_summaries(name, False)
            self.assertEqual((len(smoke), len(formal)), (6, 30))
            self.assertFalse({p.name for _, _, p in smoke} & {p.name for _, _, p in formal})
            self.assertIn("--train-subset", build_command(name, True))
            self.assertNotIn("--train-subset", build_command(name, False))


if __name__ == "__main__":
    unittest.main()
