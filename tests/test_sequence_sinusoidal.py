import math
import unittest
from argparse import Namespace

import torch

from models.registry import EXPERIMENT_REGISTRY
from models.vit_axis_sinusoidal import (
    ViTColSinusoidal,
    ViTRowSinusoidal,
    ViTSequenceSinusoidal,
)


class SequenceSinusoidalTests(unittest.TestCase):
    def setUp(self):
        self.kwargs = dict(
            img_size=32, patch_size=4, embed_dim=128, num_heads=4,
            num_blocks=1, mlp_hidden_dim=512, num_classes=10,
        )

    def test_full_grid_has_unique_fixed_vectors_and_zero_cls(self):
        for order in ("normal_row", "normal_col"):
            model = ViTSequenceSinusoidal(unfolding=order, **self.kwargs)
            self.assertEqual(tuple(model.pos_embed.shape), (1, 65, 128))
            self.assertEqual(torch.unique(model.pos_embed[0, 1:], dim=0).shape[0], 64)
            self.assertEqual(torch.count_nonzero(model.pos_embed[:, 0]).item(), 0)
            self.assertNotIn("pos_embed", dict(model.named_parameters()))

    def test_actual_encoder_input_matches_physical_coordinate_formulas(self):
        # Each 4x4 patch contains its physical row-major ID. Make projection
        # output that ID in every channel, then inspect tokens after PE addition.
        ids = torch.arange(64, dtype=torch.float32).reshape(8, 8)
        x = ids.repeat_interleave(4, 0).repeat_interleave(4, 1)
        x = x.expand(1, 3, 32, 32)
        for order in ("normal_row", "normal_col"):
            model = ViTSequenceSinusoidal(unfolding=order, **self.kwargs).eval()
            with torch.no_grad():
                model.patch_embed.proj.weight.zero_()
                model.patch_embed.proj.weight[:, 0, 0, 0] = 1
                model.patch_embed.proj.bias.zero_()
            captured = []
            hook = model.pos_dropout.register_forward_pre_hook(
                lambda module, args: captured.append(args[0].detach().clone())
            )
            with torch.no_grad():
                model(x)
            hook.remove()
            self.assertEqual(tuple(captured[0].shape), (1, 65, 128))
            for r in range(8):
                for c in range(8):
                    k = r * 8 + c if order == "normal_row" else c * 8 + r
                    expected = torch.tensor([
                        f(k / (10000 ** (2 * i / 128)))
                        for i in range(64) for f in (math.sin, math.cos)
                    ]) + (r * 8 + c)
                    torch.testing.assert_close(captured[0][0, k + 1], expected)

    def test_same_seed_backbone_and_pe_table_match_between_orders(self):
        torch.manual_seed(42)
        row = ViTSequenceSinusoidal(unfolding="normal_row", **self.kwargs)
        torch.manual_seed(42)
        col = ViTSequenceSinusoidal(unfolding="normal_col", **self.kwargs)
        for name, value in row.state_dict().items():
            torch.testing.assert_close(value, col.state_dict()[name], rtol=0, atol=0)
        torch.testing.assert_close(row.pos_embed, col.pos_embed, rtol=0, atol=0)

    def test_legacy_axis_encodings_still_share_vectors(self):
        row = ViTRowSinusoidal(**self.kwargs)
        col = ViTColSinusoidal(**self.kwargs)
        for model in (row, col):
            self.assertEqual(torch.unique(model.pos_embed[0, 1:], dim=0).shape[0], 8)
        torch.testing.assert_close(row.pos_embed[0, 1], row.pos_embed[0, 2])
        torch.testing.assert_close(col.pos_embed[0, 1], col.pos_embed[0, 9])

    def test_registration_forward_backward_and_checkpoint_reload(self):
        for name, order in (("vit_row_major_sinusoidal_1d", "normal_row"),
                            ("vit_col_major_sinusoidal_1d", "normal_col")):
            for dataset, classes in (("cifar10", 10), ("cifar100", 100)):
                with self.subTest(model=name, dataset=dataset):
                    args = Namespace(dataset=dataset, image_size=None,
                                     embedding_dropout=0., attention_dropout=0.,
                                     projection_dropout=0., mlp_dropout=0.)
                    spec = EXPERIMENT_REGISTRY[name]
                    model, config = spec.build_model(args)
                    self.assertEqual(config["unfolding"], order)
                    self.assertEqual(spec.extra_summary_fields["position_encoding"], "sinusoidal_1d")
                    self.assertEqual(spec.extra_summary_fields["position_assignment"], "sequence_slot")
                    if classes == 10:
                        self.assertEqual(sum(p.numel() for p in model.parameters()), 801034)
                    x = torch.randn(2, 3, 32, 32)
                    logits = model(x)
                    self.assertEqual(tuple(logits.shape), (2, classes))
                    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
                    loss.backward()
                    for p in model.parameters():
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(torch.isfinite(p.grad).all())
                    restored = ViTSequenceSinusoidal(**config).eval()
                    restored.load_state_dict(model.state_dict(), strict=True)
                    with torch.no_grad():
                        torch.testing.assert_close(restored(x), model.eval()(x))

    def test_rejects_coordinate_aligned_and_serpentine_variants(self):
        with self.assertRaises(ValueError):
            ViTSequenceSinusoidal(position_assignment="coordinate_aligned", **self.kwargs)
        with self.assertRaises(ValueError):
            ViTSequenceSinusoidal(unfolding="proper_row", **self.kwargs)


if __name__ == "__main__":
    unittest.main()
