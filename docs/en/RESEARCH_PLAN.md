# Research plan

## Current decision

The [latest audit](RESEARCH_AUDIT.md) prioritises independent EuroSAT replication with the two-way Highway–River confusion count specified in advance alongside accuracy and loss. A separate CIFAR-10 5k rate interaction is optional. Defer further fusion variants. No new training is implied by this plan. The [review](PROJECT_REVIEW_2026-12-25.md) records the evidence already available.

| Decision | Work required | When to stop |
|---|---|---|
| Confirm both 1D baselines | Independently generate 8 × 8 × 128 tables. Compare vectors by physical patch, including (0,1) and (1,0). Confirm zero-based patch indices and zero CLS PE. | Agree on the mapping. If conventions change, identify affected runs rather than relabelling them. |
| Align PCam | The local archives match the original author checksums. Compare the hashes with collaborators and inspect validation loss by class and duplication frequency. | If needed, use one predetermined seed for all six methods first. Never select a repeat because its test score is higher. |
| Complete the comparison | If all six datasets remain in scope, run radial PE on CIFAR-100 for seeds 42–46. | All retained methods have the same five seeds per dataset. Any new dataset requires 30 runs. |
| Replicate independently | Agree on acceptable differences before comparing implementations. EuroSAT and SVHN provide contrasting cases. | Document agreement and disagreement, including near ties. Do not require identical rankings when differences are small. |

A full PCam repeat would require 30 runs, including any initial six that used the identical protocol. Changes to data, resolution or augmentation require a separate experiment for all methods. Do not pool old and corrected runs.

## Dissertation questions

1. Under controlled training, how do No PE, learnable PE and fixed two-dimensional PE affect accuracy and run-to-run stability?
2. How do single-axis, additive, multiplicative and wavelength-shifted row and column constructions differ?
3. How does patch-to-position assignment interact with fixed PE, and which observations persist across datasets or split conditions?

The dissertation includes negative results, reduced-data tests and architectural extensions. The smaller cross-dataset study compares three references with three fixed alternatives. Fusion, hybrid PE, RoPE and squared variants are not part of that ranking.

## Protocol to retain

- Compact ViT: 64 patch tokens plus CLS, width 128, four blocks, four heads and MLP width 512. Use the same backbone within each comparison.
- Seeds 42–46. Fix the train/validation split independently of the training seed when applicable. A fixed split does not measure variation across alternative partitions.
- AdamW, batch size 128, learning rate 0.0003, weight decay 0.05 and at most 100 epochs. Monitor validation accuracy with patience 10 and minimum improvement 0.001. Plateau scheduler: patience 5, factor 0.5, floor 0.000001.
- Record training and validation each epoch. Restore the selected checkpoint and evaluate the test set once. Report test accuracy and loss, with paired seed differences against all three references.

## Data and interpretation

CIFAR-10, CIFAR-100 and SVHN use 32 px inputs. SVHN excludes the extra split and horizontal flipping. DTD uses official partition 1; EuroSAT uses an image-level stratified 70/10/20 split, not a geographic holdout; PCam uses its official slide-disjoint partitions. The latter three use 64 px RGB, bilinear resizing with antialiasing, scaling to [−1, 1] and no geometric augmentation.

Compare methods within each dataset. If reporting ranks, give each complete dataset one rank per method based on its mean and show the two preprocessing cohorts separately. Five seeds are not five independent datasets. Distinguish retrospective comparisons from new experiments whose analysis was set in advance.

## Work outside the current comparison

Only investigate a mechanism if the planned claim requires it. For example, unshifted EuroSAT controls would address the effect of shifting; matching PE norms would address scale. Neither is required simply to report the observed comparisons. Defer noise tests, additional fusion variants, new RoPE designs and a full coordinate-aligned sweep until the core comparison is settled.

---

[Project home](../../README.en.md) · [Experiment guide](EXPERIMENT_GUIDE.md)
