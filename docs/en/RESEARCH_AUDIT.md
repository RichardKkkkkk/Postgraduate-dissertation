# When does patch position matter? Evidence audit and research decisions

27 December 2026 · Compact ViT · Six datasets · **Retrospective analysis**, not a new benchmark.

**Recommendation.** Keep the six-method comparison. Lead with EuroSAT as an exception to the usual accuracy ranking, and ask where its advantage comes from. Use the validation interventions below as evidence about the trained models' behaviour. Treat the CIFAR-10 learning-rate reversal as a second, separate question. Do not add another fusion architecture.

[Full test table with intervals and source directories](../../results/reports/research_audit_20261227/selected_test_groups.csv) · [Paired effects](../../results/reports/research_audit_20261227/paired_effects.csv) · [Run and checkpoint guide](EXPERIMENT_GUIDE.md)

## 1. What was verified

- All 41 existing unit tests passed. All 630 saved summaries had a matching checkpoint that loaded strictly into the reconstructed model. Of 631 weight files, the unmatched one is a coordinate-aligned additive smoke run (seed 142). It contributes no result.
- Replaying the saved monitor and minimum improvement over 32,223 history rows reproduced all 630 selected epochs. The selected validation loss and accuracy agreed with the history. All 622 available single-label confusion matrices reproduced test accuracy. The eight CADB histories do not have these matrices. This checks records, not historical code identity or the correctness of every prediction.
- The archive contains 430 runs in 86 complete five-seed groups at 0.0003, 17 partial coordinate-aligned runs, 80 runs in 16 groups at 0.001, 56 older runs with test metrics in the training history (48 CIFAR-10 and eight CADB), and 47 smoke/diagnostic runs. Only the **first** category supplies the main table. Never pool the rates. The six-method matrix is a subset, not 175 additional runs.
- Across 124 numeric report CSVs checked, the core metrics agreed with their respective sources. This does **not** certify all metadata, chart labels, PDFs or thesis tables. The audit found three reporting hazards below.
- No training, holdout inference, model edits or changes to source results were made for this audit. New predictions came from the validation splits only. Stored test summaries and confusion matrices supply all test numbers.

### Reporting hazards to correct before circulation

1. In 181 of the 447 non-diagnostic, selected-only runs at 0.0003, the historical top-level `best_val_epoch` differs from `selected_model.epoch`. Use the latter and the selected checkpoint, not an unrelated raw peak.
2. The CIFAR-100 tables in `thesis_final_evidence_figures_v1/cifar100_selected_test_table.csv` and `thesis_selected_test_figures_v1/cifar100_selected_test_summary.csv` under `results/reports/` use CIFAR-10 head sizes. The [parameter helper](../../generate_thesis_statistics.py) fixes the dataset to CIFAR-10. The new table above uses the actual dataset: **812,644** for No PE and both shifted variants; **820,964** for Learnable. The difference is 90 × (128 + 1) = 11,610 parameters. Accuracy, loss and intervals do not change. The historical exports and generator remain unchanged.
3. `thesis_robustness_figures_v1` and `v2` contain the old 0.001 protocol. Use the named `_lr3e4` low-data and CIFAR-100 sources. A shared model name or the current transform implementation does not prove that historical source versions were identical.

## 2. A fair reading of the six datasets

All entries below are mean **selected-checkpoint test accuracy (%)**, not validation. The last column is column-major minus row-major in percentage points (pp). For the full accuracy, cross-entropy and paired intervals see the [detailed review](PROJECT_REVIEW_2026-12-25.md). Row and column mean full 1D indices `r × W + c` and `c × H + r`, not the old single-axis encodings. Both apply the same sinusoidal schedule to zero-based patch indices; CLS has a separate zero PE.

| Dataset | Row 1D | Col 1D | Learnable | Shifted add | Shifted mult | Radial | Col − row (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 76.760 | 77.846 | 78.602 | 77.148 | 78.082 | 75.644 | +1.086 ± 1.292 |
| CIFAR-100 | 46.864 | 47.720 | 50.396 | 46.680 | 48.218 | — | +0.856 ± 1.165 |
| SVHN | 93.798 | 93.805 | 94.033 | 92.918 | 93.143 | 89.090 | +0.006 ± 0.240 |
| DTD | 12.915 | 12.670 | 15.309 | 13.149 | 14.128 | 14.277 | −0.245 ± 0.610 |
| EuroSAT | 88.533 | 88.581 | 89.252 | 90.811 | 90.807 | 90.304 | +0.048 ± 0.943 |
| PCam | 80.728 | 80.282 | 81.731 | 81.303 | 81.294 | 81.246 | −0.446 ± 0.733 |

Learnable has the highest mean accuracy among available methods on five datasets. None of the six column-minus-row intervals excludes zero; this does not establish equivalence. Shifted multiplication exceeds shifted addition by 0.934 ± 0.113 pp on CIFAR-10 and 1.538 ± 1.373 pp on CIFAR-100. The other four differences have intervals crossing zero. On EuroSAT the two methods differ by less than 0.004 pp, but addition has lower mean test loss (0.3578 versus 0.4185). On CIFAR-10 shifted multiplication has lower mean loss than Learnable despite lower accuracy. Neither metric supports a universal ordering.

The matrix contains 35/36 cells (175/180 runs). The only gap is CIFAR-100 Radial, seeds 42–46. Report the five methods common to all six datasets, or six methods on the five complete datasets. Never silently assign Radial a rank on CIFAR-100.

## 3. EuroSAT: which errors changed?

The two shifted methods exceeded all three reference methods in test accuracy on each seed. Relative to Learnable, the gains were **+1.559 ± 0.536 pp** for addition and **+1.556 ± 0.701 pp** for multiplication. Counts below are means over seeds, not numbers of unique images recovered.

| Selected test outcome | Learnable | Shifted add | Shifted mult |
|---|---:|---:|---:|
| Correct out of 5,400 | 4,819.6 | 4,903.8 | 4,903.6 |
| Highway recall (%) | 79.88 | 84.96 | 85.08 |
| River recall (%) | 82.16 | 86.60 | 87.00 |
| Highway mistaken for River or vice versa, out of 1,000 | 60.0 | 37.0 | 37.6 |
| Share of net gain from the two classes | — | 47.6 / 84.2 = 56.5% | 50.2 / 84.0 = 59.8% |

Both recalls improved in all five paired seeds for both methods. The two classes comprise 18.5% of test observations. They were identified **after** inspecting results. The 47.6 and 50.2 are net changes across all predictions of these classes, not just fewer mutual confusions.

On the **validation** set, the same two-way confusion counts out of 500 were 23.0, 13.0 and 14.6 respectively. After shuffling the mapping between patches and positions, they became 34.2, 34.5 and 33.1. Across all 2,700 validation images the accuracy gaps versus Learnable changed from +1.000 to −0.780 pp and from +0.815 to −0.052 pp. The paired reductions in these gaps were 1.780 ± 1.065 and 0.867 ± 0.836 pp. A useful hypothesis is that preserving layout helps these models distinguish visually similar classes. This manipulation also breaks many other relationships. It neither isolates linear structures nor identifies the frequency shift as the cause.

[All six methods: original and intervened counts](../../results/reports/research_audit_20261227/eurosat_highway_river.csv)

## 4. How much do trained classifiers depend on position?

For 300 selected checkpoints, the original assignment reproduced all 300 recorded validation accuracies. The probe kept the weights, patch pixels, CLS and positional tables fixed. In evaluation mode it changed which physical patch occupied each position. This is **not** reordering a sequence while moving its PE with it. It is also not pixel rotation, noise robustness or a new test ranking.

| Dataset | Learnable: validation accuracy drop after shuffling (pp) | Predictions changed (%) | Shifted mult: drop (pp) |
|---|---:|---:|---:|
| SVHN | 76.43 ± 0.75 | 81.58 | 73.60 ± 1.73 |
| CIFAR-10 | 26.32 ± 0.54 | 42.30 | 18.60 ± 1.42 |
| CIFAR-100 | 19.83 ± 0.89 | 58.38 | 16.84 ± 0.48 |
| EuroSAT | 1.77 ± 0.42 | 7.83 | 2.64 ± 0.61 |
| DTD | 0.60 ± 0.43 | 22.59 | 1.63 ± 0.51 |
| PCam | 0.42 ± 0.05 | 3.75 | 0.50 ± 0.22 |

A small net accuracy change can hide many changed decisions, particularly on DTD, where accuracy is already low. Cross-dataset comparisons also differ in class count, accuracy range, augmentation, patch size and training budget. These are properties of the fitted models under this intervention, not intrinsic scores of the datasets.

- **Control:** No PE on CIFAR-10, CIFAR-100 and SVHN changed no predicted labels under any permutation. Unshifted addition, multiplication and radial PE changed no predicted labels under grid transposition wherever evaluated. Their encodings are symmetric in the two coordinates.
- **SVHN:** transposing the grid without transposing patch interiors reduced Learnable accuracy by 58.56 pp, but shifted multiplication by only 0.71 pp. A random reassignment hurt both. Distinct shifted vectors need not mean strong sensitivity to swapping axes. Centred learned vectors were more similar vertically than horizontally (0.870 vs 0.699), yet the two full-index baselines were essentially tied in mean test accuracy. Directional structure in a table does not imply a better traversal.
- **CIFAR-10:** reversing patch rows cost Learnable 31.98 pp, reversing columns 0.28 pp. Training includes horizontal flips; SVHN has a different transform policy. Reversing columns is not an image flip. The source of this asymmetry remains open.

Patch permutation has [prior work](https://arxiv.org/abs/2205.12551). The question here is how matched trained models react to particular assignment changes, not whether shuffling itself is new.

## 5. Low data: a reversal, not a universal threshold

CIFAR-10, shifted multiplication minus Learnable. Positive accuracy differences and negative loss differences favour shifted multiplication. Each contrast is paired within seed. The two learning rates are separate historical protocols.

| Training examples | Test accuracy Δ at 0.0003 (pp) | Test loss Δ at 0.0003 | Test accuracy Δ at 0.001 (pp) |
|---:|---:|---:|---:|
| 1,000 | +3.372 ± 0.819 | −0.2240 ± 0.1363 | +2.544 ± 1.350 |
| 5,000 | +1.120 ± 0.661 | −0.0488 ± 0.0449 | −1.812 ± 0.701 |
| 10,000 | −0.648 ± 0.665 | −0.0193 ± 0.1329 | −0.954 ± 2.102 |
| 45,000 | −0.520 ± 0.374 | −0.0136 ± 0.1213 | Not compared |

At 1k both protocols favour the fixed method on both metrics in every seed. Higher accuracy does not mean lower variance. At 5k all five signs reverse. The paired difference of the accuracy gaps (0.0003 minus 0.001) is **+2.932 ± 1.248 pp**. Learnable barely changes (55.280% → 55.176%); shifted multiplication changes from 53.468% to 56.296%. The validation gaps also reverse (−1.364 → +1.072 pp). The saved data, model and training settings match across the 60 corresponding pairs apart from the rate. Historical source versions are not pinned. This is a retrospective interaction, not a causal estimate from a prospectively designed study.

There are 8, 40, 79 and 352 optimiser steps per epoch at the four training sizes. Scheduler and patience are epoch-based. At roughly 350 steps the validation gaps are +3.124, +3.044, +3.108 and +2.484 pp (epochs 44, 9, 4 and 1). These are approximate comparisons at unequal update counts. On full data alone that gap changes from +2.484 to −0.688 pp by epoch 5. The seed controls both subset sampling and training randomness; subsets are nested within seed, not stratified. Compare update-matched validation histories before inferring a sample-size effect.

## 6. What to retain, qualify or stop

**PCam.** The [authors' archive manifest](https://github.com/basveeling/pcam#download) assigns compressed checksum prefixes d8c2 / 60a7 to validation images / labels and d5b6 / 2b85 to test. That matches [this repository](../../prepare_external_pe_data.py). The [torchvision loader](https://github.com/pytorch/vision/blob/main/torchvision/datasets/pcam.py) labels the two pairs the other way round. All six compressed archives and their decompressed files matched locally. Agree on checksums with collaborators, not just filenames. This check does not imply a split error in the present results.

In the common window from epoch 1 to 12, mean train accuracy rose from 81.86% to 95.40%. Validation accuracy moved from 76.25% to 75.32% (21/30 fell); validation loss went from 0.522 to 0.754 (30/30 rose). This is consistent with overfitting, not proof of a particular cause. Of 42,119 training records beyond the first occurrence of each exact RGB image, 41,955 were positive. Analyse validation recall and loss by class and duplicate frequency before considering retraining. Do not silently deduplicate the benchmark.

**Data checks.** The three external split fingerprints matched 90/90 saved configs. Exact-pixel checks at native resolution for CIFAR, SVHN and PCam and resized 64 px for DTD and EuroSAT found no cross-split matches for CIFAR-10, SVHN or EuroSAT. For CIFAR-100 and DTD, respectively, 9 and 1 unique train images also appeared in test; 1 and 6 validation images also appeared in test. PCam had 33 shared train–validation image hashes but none shared with test. A hash check cannot detect near-duplicates or shared acquisition contexts. DTD uses only partition 1. Its mean final train and validation accuracies, 91.33% and 12.05%, limit what can be inferred about positional information.

**Unfolding and fusion.** Seven of 17 coordinate-aligned records have an equivalent sequence-slot assignment with the same order and positional table. All 367 corresponding history rows match, as do selected epochs and test metrics. These are checks of equivalence, not independent replications. In the sequence-slot studies, changing the mapping can matter: CIFAR-10 multiplicative PE falls from 77.536% in normal row order to 74.834% in serpentine column order. Do not attribute this to token adjacency in global attention.

Moving the direct fusion head from single-axis to full-index branches yields +1.282 ± 0.861 pp. The full-index MLP variant reaches 77.822% at 1,798,538 parameters, compared with 78.602% at 809,354 for Learnable. Adding a trainable scalar times a fixed unshifted table to an unconstrained learned table does not enlarge the set of possible tables. It may change optimisation. The order-matched hybrid gain is +0.086 ± 0.323 pp. Keep these as ablations, alongside squared variants. No case for expanding them now. CADB is a different task and the current main results cannot establish a RoPE comparison.

## 7. Next decision

1. **For the supervisors' comparison:** agree on the two physical-index formulas and PCam checksums. If six datasets and six methods remain mandatory, complete only the five CIFAR-100 Radial runs. Let the independent implementation check the EuroSAT result first.
2. **For a focused follow-up:** freeze the EuroSAT hypotheses before seeing another split. Use all six methods with matched seeds and a predeclared replication split, ideally geographically disjoint where metadata permit. Primary endpoint: accuracy against Learnable; report both 1D references, loss and the Highway–River error count regardless of sign. On validation, compare an intact layout, a block rearrangement preserving local neighbourhoods and a random arrangement with comparable displacement. A fresh random split of these same images is a sensitivity check, not external validation. If the class pattern disappears, report that and stop. Isolating the frequency shift would need unshifted controls.
3. **Optional, separate study:** replicate the CIFAR-10 5k interaction with two methods × two learning rates × five fresh matched seeds = 20 runs. Freeze the sampling and evaluation schedule, use identical subsets within each pair, and predefine the difference of differences. Do not reuse the test metric to tune the budget.

**Readiness for a paper.** Contribution: a controlled comparison with a specific exception, not a new architecture. Writing: separate accuracy, loss and perturbation sensitivity. Experimental strength: five matched seeds but one split per principal dataset. Coverage: one missing cell. Method: the intervention is diagnostic, and the class analysis is post hoc. These constraints rule out claims of universal superiority or a proved mechanism.

## Reproduction notes

- All new tables use seeds 42–46, split seed 42 where applicable, and mean ± `2.776 × sample SD / √5`. Differences are formed within seed before calculating uncertainty. An older table uses the unrounded t multiplier for the low-data comparison (0.662 vs 0.661 pp at 5k). No multiplicity adjustment was applied. These intervals describe variation across runs, not independent datasets, image sampling or all possible permutations.
- [Validation counts](../../results/reports/research_audit_20261227/validation_assignment_counts.csv) contain numbers correct and prediction changes relative to identity. [Validation summaries](../../results/reports/research_audit_20261227/validation_assignment_summary.csv) report identity accuracy, drops in pp and changes in per cent. The 300 checkpoints cover 175 main comparisons, 65 full-data controls and 60 low-data runs (two methods, two rates). These are existing runs, not additional seeds.
- Load the selected state strictly, switch to evaluation and inference mode, and reuse the full validation set. For each checkpoint retain its original 64-element patch order `o`. For each permutation `p`, replace the in-memory patch order with `p[o]`, always starting from the original. Permute the 8 × 8 index grid by transposition, row reversal (tb), column reversal (lr) or three CPU `torch.randperm(64)` calls with individual generator seeds 1250, 1251 and 1252. Do not move the positional table. One shared permutation per condition applies to all images and all models. Average random conditions within each training seed before calculating intervals. No weights are written.
- Learned-table cosine: remove CLS, subtract each channel's spatial mean, normalise each patch vector and average horizontal or vertical neighbour cosines over 56 pairs per axis. The difference is horizontal minus vertical.
- The EuroSAT CSV includes all six methods for each seed. `saved_test` uses the existing confusion matrices only. `validation` contains fresh inferences. The two-way confusion column sums the off-diagonal Highway–River entries. Only the original assignment is reported for test.
