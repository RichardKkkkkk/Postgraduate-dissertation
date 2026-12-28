# Implementation notes

These notes consolidate the recurring questions from the development log. Examples assume the compact model with width 128, four attention heads, four blocks and an MLP hidden width of 512.

## From pixels to tokens

A dataset returns an image and a label. A data loader forms batches and controls shuffling and worker processes. The ViT uses a convolution whose kernel and stride equal the patch size. It does not use overlapping patches.

```python
x = self.proj(x)                         # [B, 128, 8, 8]
x = x.flatten(2).transpose(1, 2)        # [B, 64, 128]
x = x.index_select(1, self.patch_order) # [B, 64, 128]
```

Both 32 px inputs with 4 px patches and 64 px inputs with 8 px patches give 64 tokens. The model prepends the classification token (CLS). Fixed PE has shape `[1, 65, 128]` and broadcasts across the batch. Its CLS row is zero. This is different from the first patch's sinusoidal vector at index zero, whose cosine channels equal one.

## Position conventions

For a zero-based physical patch `(r, c)` on a grid with height H and width W, the row-major sequence index is `r*W + c`; the column-major index is `c*H + r`. Current implementations use square grids. On an 8 × 8 grid the patch at (2, 3) receives index 19 or 26 respectively.

For pair index i from 0 to 63 and width D = 128:

```text
S(p)[2i]     = sin(p / 10000^(2i/D))
S(p)[2i + 1] = cos(p / 10000^(2i/D))
```

The same frequency is used for both channels of each pair. In the shifted variants the column component C uses exponent `(2i+1)/D` in **both** channels. The row component R keeps the original exponent.

| Variant | Patch position term |
|---|---|
| No PE | No term |
| Learnable | One trainable vector per slot, including CLS; initialised to zero |
| Single-axis | S(r) or S(c); the other coordinate is discarded |
| Full-index 1D | S(rW+c) or S(cH+r) |
| Additive | R + C |
| Multiplicative | Element-wise product of R and C |
| Squared multiplicative | Square each component of the product, discarding its sign |
| Radial | S(sqrt(r²+c²)), measured from the top-left corner |
| Hybrid | L + αP, where P is the unshifted multiplicative table, L is learnable and α is an unconstrained trainable scalar initialised to zero |

The hybrid uses column-major order. It is a single classifier. Since L can absorb αP, the fitted scalar alone cannot measure the independent value of the fixed component.

### What changes when patches are reordered?

`normal_row` and `normal_col` traverse rows and columns. `proper_row` and `proper_col` reverse alternate rows and columns respectively.

- With `sequence_slot`, reorder patches and then apply the existing position table by slot. The vector assigned to a particular physical patch may change.
- With `coordinate_aligned`, apply the same permutation to the patch rows of the table. Leave CLS untouched. With fixed weights and dropout disabled, the global attention backbone should give the same CLS logits up to rounding.
- The full-index 1D baselines deliberately use slot assignment. Reordering the table with the tokens would remove the intended difference.

The following measurements are properties of the raw 8 × 8 tables, before LayerNorm. Distances are mean Euclidean distances over 56 neighbouring physical pairs per direction. CLS is excluded.

| Fixed PE | Distinct vectors | Mean L2 norm | Horizontal distance | Vertical distance |
|---|---:|---:|---:|---:|
| Row-only / Column-only | 8 each | 8.00 | 0 / 1.95 | 1.95 / 0 |
| Row-major 1D | 64 | 8.00 | 1.95 | 6.05 |
| Column-major 1D | 64 | 8.00 | 6.05 | 1.95 |
| Additive | 36 | 15.45 | 1.95 | 1.95 |
| Multiplicative | 36 | 7.43 | 1.36 | 1.36 |
| Shifted Add | 64 | 15.46 | 1.82 | 1.95 |
| Shifted Mult | 64 | 7.44 | 1.27 | 1.35 |
| Radial | 34 | 8.00 | 1.29 | 1.29 |

Unshifted addition and multiplication are symmetric under swapping r and c. The eight diagonal positions and 28 off-diagonal pairs give 36 distinct vectors. Shifting the column frequencies breaks this symmetry on the measured grid. Distinct vectors do not guarantee better classification. The difference in norms also limits claims about the effect of the combination rule alone.

### Rotary embeddings

RoPE rotates patch queries and keys rather than adding a table to the input. Values and CLS are not rotated. The 1D version uses sequence positions. The axial 2D version splits each head into two halves for row and column rotations. Neither is in the current six-method comparison.

## Targets, metrics and selection

For single-label classification the predicted class is the largest logit. In the confusion matrix rows represent targets and columns represent predictions. Flattening each pair to `target*K + prediction` allows a single count operation followed by a reshape to `[K, K]`. Empty classes still have a row and column.

CADB Elements is multi-label. Compare each sigmoid output to the threshold. Bit accuracy counts correct label decisions; subset accuracy requires every label for an image to match. Sparse labels can make bit accuracy high even when rare positives are missed. Check recall, F1 and positive counts before interpreting a zero score.

A validation accuracy increase from 0.8000 to 0.8005 does not clear a minimum improvement of 0.001. The raw peak, selected checkpoint and stopping epoch may therefore differ. Read the selected epoch from `selected_model.epoch`.

## Fusion

Mean fusion averages the two CLS representations, with an optional MLP. Bidirectional cross-attention uses the row sequence as queries and column tokens as keys and values, then reverses the roles using the original sequences. Each residual follows the query branch. The classifier receives concatenated updated CLS vectors.

The old row/column fusion encoders both store patches in `normal_row` order.
Their positional vectors are `S(r)` and `S(c)`: patches sharing a row or column
receive the same axis-specific vector. In the new full-index variant, the row
branch assigns `S(r*Nc+c)` and the column branch assigns `S(c*Nr+r)` by using
row-major and column-major patch order with a sequence-slot sinusoidal table.
This changes the physical patch-to-PE mapping as well as the token order.

For a batch of size `B` and compact embedding dimension 128, each encoder's
`forward_features(x)` returns a CLS representation with shape `(B, 128)`.
`torch.cat((row_latent, col_latent), dim=1)` joins features rather than samples,
producing `(B, 256)`. The direct variant applies `nn.Linear(256, num_classes)`
to that tensor. Its `nn.Identity()` fusion module adds no trainable parameters.
The MLP variant retains the old `LayerNorm → Linear(256, 512) → GELU →
Linear(512, 128)` projection before a `Linear(128, num_classes)` head.

Both branches are called in the same `forward` pass; a single classification
loss backpropagates through the prediction head and both encoder paths. Tests
check nonzero gradients on both patch projections, the expected patch orders
and PE vectors, and parameter-count matching within each head type. The three
new variants also passed one-epoch CIFAR-10 smoke runs on tiny subsets; those
test scores are pipeline checks, not comparative evidence.

## Five-seed epoch curves versus final test comparisons

For an epoch-based comparison, aggregate only validation values that exist
for all five seeds of a given model. If early stopping ends the five runs at
different times, the plotted curve stops at the last common epoch; otherwise
the apparent late-epoch mean would silently use fewer runs. At each plotted
epoch, the 95% t interval is `mean ± 2.776445 × sample_SD / sqrt(5)`.
This band describes variation over the five complete runs, not variation
between independently sampled dataset splits when the split seed is fixed.
Final test accuracy and loss belong in a separate selected-checkpoint table:
the test set is evaluated once per run after validation chooses the checkpoint.
## External data loading

Dataset preparation keeps train/validation/test membership fixed before
training seed is applied. Each loader emits RGB tensors `(B, 3, 64, 64)` and
integer labels `(B,)`; 8-pixel patches yield 64 patch tokens plus CLS. PCam
streams images through worker-local HDF5 file handles instead of pickling an
open handle or loading the full corpus into RAM. `__getstate__` resets the
handle on Windows worker spawn, and the first access reopens it in that worker.

---

[Project home](../../README.en.md) · [Experiment guide](EXPERIMENT_GUIDE.md) · [Research plan](RESEARCH_PLAN.md)
