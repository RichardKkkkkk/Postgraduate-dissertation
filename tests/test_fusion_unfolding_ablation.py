import unittest
from argparse import Namespace

import torch
from torch import nn

from models.registry import EXPERIMENT_REGISTRY
from models.vit_axis_sinusoidal import (
    ViTRowColFusionAblation,
    ViTRowColLatentFusion,
)


class FusionUnfoldingAblationTests(unittest.TestCase):
    def setUp(self):
        self.kwargs = {
            "img_size": 32,
            "patch_size": 8,
            "in_channels": 3,
            "embed_dim": 32,
            "num_heads": 4,
            "mlp_hidden_dim": 64,
            "num_blocks": 1,
            "num_classes": 3,
        }

    def test_full_index_branches_assign_unique_sequence_positions(self):
        model = ViTRowColFusionAblation(
            encoder_scheme="full_index", fusion_head="direct", **self.kwargs
        )
        row = model.row_encoder
        col = model.col_encoder

        self.assertEqual(row.axis, "sequence")
        self.assertEqual(col.axis, "sequence")
        self.assertEqual(row.patch_embed.unfolding, "normal_row")
        self.assertEqual(col.patch_embed.unfolding, "normal_col")
        self.assertEqual(row.patch_embed.patch_order.tolist(), list(range(16)))
        self.assertEqual(col.patch_embed.patch_order[:5].tolist(), [0, 4, 8, 12, 1])
        self.assertEqual(row.pos_embed.shape, (1, 17, 32))
        self.assertTrue(torch.equal(row.pos_embed, col.pos_embed))
        self.assertEqual(torch.unique(row.pos_embed[:, 1:], dim=1).shape[1], 16)

        # Physical patch (row 0, column 1) receives S(1) in the row branch
        # and S(4) in the column branch, not the old S(row)/S(column) pair.
        physical_patch = 1
        row_slot = row.patch_embed.patch_order.tolist().index(physical_patch)
        col_slot = col.patch_embed.patch_order.tolist().index(physical_patch)
        self.assertEqual((row_slot, col_slot), (1, 4))
        self.assertFalse(
            torch.equal(row.pos_embed[:, row_slot + 1], col.pos_embed[:, col_slot + 1])
        )

    def test_axis_direct_changes_only_the_head_relative_to_legacy(self):
        direct = ViTRowColFusionAblation(
            encoder_scheme="axis", fusion_head="direct", **self.kwargs
        )
        legacy = ViTRowColLatentFusion(**self.kwargs)
        self.assertEqual(direct.row_encoder.axis, legacy.row_encoder.axis)
        self.assertEqual(direct.col_encoder.axis, legacy.col_encoder.axis)
        self.assertTrue(torch.equal(direct.row_encoder.pos_embed, legacy.row_encoder.pos_embed))
        self.assertTrue(torch.equal(direct.col_encoder.pos_embed, legacy.col_encoder.pos_embed))
        self.assertIsInstance(direct.fusion, nn.Identity)
        self.assertEqual(direct.head.in_features, 64)

    def test_full_index_mlp_matches_legacy_capacity(self):
        full_index_mlp = ViTRowColFusionAblation(
            encoder_scheme="full_index", fusion_head="mlp", **self.kwargs
        )
        legacy = ViTRowColLatentFusion(**self.kwargs)
        count = lambda model: sum(parameter.numel() for parameter in model.parameters())
        self.assertEqual(count(full_index_mlp), count(legacy))
        self.assertIsInstance(full_index_mlp.fusion[1], nn.Linear)
        self.assertEqual(full_index_mlp.head.in_features, 32)

    def test_matched_seed_initialises_shared_weights_identically(self):
        torch.manual_seed(42)
        legacy = ViTRowColLatentFusion(**self.kwargs)
        torch.manual_seed(42)
        full_index_mlp = ViTRowColFusionAblation(
            encoder_scheme="full_index", fusion_head="mlp", **self.kwargs
        )
        for name, weight in legacy.state_dict().items():
            with self.subTest(name=name):
                self.assertTrue(torch.equal(weight, full_index_mlp.state_dict()[name]))

        torch.manual_seed(42)
        axis_direct = ViTRowColFusionAblation(
            encoder_scheme="axis", fusion_head="direct", **self.kwargs
        )
        torch.manual_seed(42)
        full_index_direct = ViTRowColFusionAblation(
            encoder_scheme="full_index", fusion_head="direct", **self.kwargs
        )
        for name, weight in axis_direct.state_dict().items():
            with self.subTest(name=name):
                self.assertTrue(torch.equal(weight, full_index_direct.state_dict()[name]))

    def test_both_branches_receive_gradient(self):
        model = ViTRowColFusionAblation(
            encoder_scheme="full_index", fusion_head="direct", **self.kwargs
        )
        logits = model(torch.randn(2, 3, 32, 32))
        self.assertEqual(tuple(logits.shape), (2, 3))
        logits.square().mean().backward()
        for encoder in (model.row_encoder, model.col_encoder):
            gradient = encoder.patch_embed.proj.weight.grad
            self.assertIsNotNone(gradient)
            self.assertGreater(gradient.abs().sum().item(), 0)

    def test_registered_variants_store_ablation_factors(self):
        names = (
            "vit_row_col_axis_direct_fusion",
            "vit_row_col_full_index_mlp_fusion",
            "vit_row_col_full_index_direct_fusion",
        )
        args = Namespace(
            dataset="cifar10",
            image_size=None,
            embedding_dropout=0.0,
            attention_dropout=0.0,
            projection_dropout=0.0,
            mlp_dropout=0.0,
        )
        for name in names:
            with self.subTest(name=name):
                model, config = EXPERIMENT_REGISTRY[name].build_model(args)
                self.assertEqual(model.encoder_scheme, config["encoder_scheme"])
                self.assertEqual(model.fusion_head, config["fusion_head"])
                self.assertEqual(config["num_classes"], 10)


if __name__ == "__main__":
    unittest.main()
