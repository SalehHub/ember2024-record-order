# Find a result

[results/](../results/) holds our saved results. If you
[train the models yourself](../README.md#3-train-the-models-yourself-optional), your files
in `work/results/` have the same names, so you can compare them with ours.

## Tables and figures of the paper

1. Open the file named beside the table.
2. Find the model, training copy and seed of the row you want. [The lists below](#read-the-columns)
   give their names in the files. Tables without a Seed column use seed 17.
3. Keep the rows described in the last column.

**Main threshold** means that `calibration` is `native` and `target` is `0.001`. **Matched**
means that `view` equals `train`.

| In the paper | File | Rows and columns |
| --- | --- | --- |
| Table 2 | [population](../results/population.csv) | The total is the sum of the rows |
| Table 3 | [class_audit](../results/class_audit.csv) | "Both empty" is `rows` minus `available` |
| Table 4 | [points](../results/points.csv) | `population` is `full`. `features` is `S`, `SA` (merged), `Random`, `First` or `Last` |
| Table 5, Fig. 2 | [comparisons](../results/comparisons.csv) | `population` is `full`. `difference` is `First-SA`, `Last-SA` or `Random-SA`. Intervals run from `both_lo` to `both_hi`. The ranking is `retro_change_pp` where `metric` is `tpr` |
| Table 6 | [metrics](../results/metrics.csv) | Main threshold. Calibration FP is `cal_fp_native`. `view` is matched, `merged`, `empty` or the opposite copy |
| Table 7 | [metrics](../results/metrics.csv) | Main threshold. `view` is matched or `merged` |
| | [paired](../results/paired.csv) | Main threshold. `metric` is `tpr` for first copies and `fpr` for last copies. "Files" is `merged_count` minus `native_count`. Intervals run from `lo_b2` to `hi_b2` |
| Table 8 | [effect_sensitivity](../results/effect_sensitivity.csv) | One row for each model and copy. `delta_pp` is the change with seed 17 |
| Table 9 | [unique_audit](../results/unique_audit.csv) | `period` is `test`. The share is `available` divided by `rows` |
| | [formats](../results/formats.csv) | Main threshold. Each change is `merged` minus matched, in `tpr` for first copies and `fpr` for last copies |
| Table 10 | [annotation_strata](../results/annotation_strata.csv) | `view` is `merged` |
| | [challenge](../results/challenge.csv) | Main threshold. `detected` and `without` are the last two columns |
| Table 11 | [family_controls](../results/family_controls.csv) | `stratum` is `prior_name`, `new_name` or `no_name`. `view` is matched or `merged` |
| Table 12 | [metrics](../results/metrics.csv) | Main threshold. `train` and `view` are `merged` |
| | [retrospective_roc](../results/retrospective_roc.csv) | `train` and `view` are `merged`. `tpr` is the last column |
| Table 13 | [comparisons](../results/comparisons.csv) | `population` is `full` (all files) or `refit` (annotated files). `difference` is `SA-S` or `SCA-SC`. Intervals and ranking as in Table 5 |
| Table 14 | [tree_seeds](../results/tree_seeds.csv) | `sc` stands for S+C and `sca` for S+C+A |
| Table 15 | [name_permutation](../results/name_permutation.csv) | Means of the 20 draws. Changed decisions are `tp_added` + `tp_removed` + `fp_added` + `fp_removed`. The rate is their sum divided by the sum of `changed` |
| Table 16 | [metrics](../results/metrics.csv) | `target` is `0.001` and `view` is `merged`. `calibration` is `native` for the original threshold and `merged` for the new one. Calibration FP is `cal_fp_merged` |
| Table 17 | [bounds](../results/bounds.csv) | Main threshold. Divide `tp_low` and `tp_high` by `tp_n`, and `fp_low` and `fp_high` by `fp_n` |
| | [auc](../results/auc.csv) | `auc_low` to `auc_high`, and `auc_random_mean` |
| | [weekly_orders](../results/weekly_orders.csv) | `last_weeks` is `-1`, which covers all 4,096 choices. `auc_min` to `auc_max` |
| Table 18 | [correction_budget](../results/correction_budget.csv) | `k` is 5459, 54592 or 272964 |
| Table 19 | [routing](../results/routing.csv) | `period` is `cal` for the calibration column and `test` for the others. The columns are `fp_either`, `fpr_either`, `tpr_empty`, `tpr_full`, `mean_tpr` and `tpr_both` |
| Fig. 1 | [coverage](../results/coverage.csv) | All rows |
| Fig. 3 | [annotation_strata](../results/annotation_strata.csv) | `view` is matched. Each bar is the first or last copy minus `merged` |
| Fig. 4 | [weekly](../results/weekly.csv) | Main threshold. `metric` is `tpr` for first copies and `fpr` for last copies. Lines show seed 17, and the shading covers all three |
| Fig. 5 | [weekly_orders](../results/weekly_orders.csv) | Seed 17. `last_weeks` is 0 to 12 |

To draw the figures from these files, after [installing the requirements](../README.md#setup):

```sh
python -m study.metrics.figures --results results --output runs/figures
python -m study.metrics.placement_figure --results results --output runs/figures
```

## Numbers given only in the text

| Section | Result | File |
| --- | --- | --- |
| I | Pairs with the same analysis date | `scan_ties` |
| III-B | Agreement of the two releases, repeated hashes | `integrity`, `version_audit`, `repeat_check` |
| III-C | Annotated and empty pairs | `integrity`, `weekly_audit` |
| IV-A | Files submitted on the previous day in UTC | `timestamp_checks` |
| IV-C | Number of names | `vocabulary` |
| IV-F | Annotated benign files in each calibration week | `coverage` |
| IV-G | Checks of the code | [`checks/`](experiments.md#what-this-repository-leaves-out), `observed_names` |
| V-A | Share of the added detections in annotated files | `annotation_strata` |
| V-A | Smallest and largest weekly difference | `contrast_weeks` |
| V-A | First or last copies against random copies | `comparisons`, where `difference` is `First-Random` or `Last-Random` |
| V-A | Number of near-duplicate files | `similar_files`, one row where `similar` is `True`. Add `malicious` and `benign`. All 18 such rows count the same files |
| V-A | First or last copies against merging, without near-duplicate files | `similar_files`, where `similar` is `False`. The recall is `tp` divided by `malicious`, and the false positive rate is `fp` divided by `benign`. The two rows of a model add up to all test files |
| V-C | Changes for the other models and for random copies | `paired` |
| V-D | Other block lengths and calibration weeks | `paired` (`lo_b1` to `hi_b4`), `two_period_resampling`, `calibration_weeks` |
| V-D | Lost detections of .NET and ELF files | `formats` |
| V-D | Without repeated feature vectors, or with every occurrence | `vector_controls`, `repeats_included` |
| V-E | Files with new family names, challenge files | `family_controls`, `overlap`, `challenge`, `challenge_audit` |
| V-F | Recall at 272 false alarms, false alarms of the MLP with counts | `points`, where `population` is `full` |
| V-F | Adding the presence bit or the counts | `comparisons`, where `difference` is `SB-S` or `SC-S` |
| V-F | Training on all files and testing on annotated files | `comparisons`, where `population` is `restricted` |
| V-F | Recall of each feature set on annotated files | `points`, where `population` is `refit` |
| V-G | Scores before rounding to 1 | `margins` |
| VI-B | AUC when each copy is used in six weeks | `weekly_orders`, where `last_weeks` is `6` |
| VI-B | Detections that depend on the copy | `bounds` (`tp_unstable`), `metrics` |
| VI-D | The six methods with all three seeds | `routing` |
| VI-D | Joint allocation against an equal split | `routing_differences` |
| VI-D | Files that keep their annotations with probability 0.9 | `retention` |
| VII-A | Last-copy share in each weekly file | `weekly_audit` |
| VII-A | Repeated records in other datasets | `cross_dataset_audit` |
| VII-B | [The three affected studies](experiments.md#check-two-affected-studies) | `affected_labels`, `affected_prototype`, `unique_audit` |

## Read the columns

| `method` | Model and inputs in the paper |
| --- | --- |
| `bit` | Presence rule, B |
| `logistic` | LR, A |
| `static`, `plus_bit`, `plus_tokens` | LightGBM with S, S+B or S+A |
| `counts`, `counts_names` | LightGBM with S+C or S+C+A |
| `mlp_static`, `mlp_tokens` | MLP with S or S+A |
| `static`, `merged_upper`, `random_upper`, `separate`, `half`, `joint` | In Table 19, the six rows of each model, in this order |

S means static features, B the presence bit, C the three counts and A the annotation names.
`points`, `comparisons` and `contrast_weeks` use these letters instead of `method`, and
[explain which files were used](experiments.md#what-the-comparisons-mean).

| Column | Meaning |
| --- | --- |
| `period` | `fit` is training, `cal` is calibration and `test` is testing |
| `train` | The copy kept in the training files: `first`, `last`, `random` or `merged` |
| `view` | The copy given to the model at test time. `empty` has no annotations |
| `calibration` | Where the threshold comes from. `native` uses the same copy as `train`, `merged` uses merged records, `upper` uses the higher score of the two copies, and `fixed` is a score of 0.5 |
| `target` | Highest share of false alarms allowed in the calibration weeks |
| `cut` | The threshold. A file is flagged when its score is above it |
| `y` | 1 for malware and 0 for benign |
| `a`, `b`, `available` | Files with annotations in the first copy, the last copy and either copy |
| `tp`, `fp`, `tpr`, `fpr` | Detections, false alarms and their rates from 0 to 1 |
| `added`, `removed` | Files flagged only by the first or only by the second model in `difference`. ΔTP and ΔFP are `added` minus `removed` |
| `similar` | `True` for test files that are near-duplicates of a training or calibration file of the same type, with a TLSH distance of 30 or less |

Names ending in `_pct` are percentages, and names ending in `_pp` are percentage points.
`lo` and `hi` are the ends of a 95% interval. `b1`, `b2` and `b4` draw test weeks in blocks of
one, two and four. `fixed` draws only test weeks, and `both` also draws calibration weeks.

## Other files

| Files | Content |
| --- | --- |
| `format_audit`, `period_audit` | Annotations by file type, period and class |
| `one_bit_check`, `direct_audit`, `direct_scores` | A second reading of the raw records |
| `reference_models` | The published EMBER2024 models |
| `utc_sensitivity` | Table 7 with the weeks set in UTC |
| `ablation`, `ablation_weekly`, `vs_static` | The effect of adding features |
| `allocation_frontier` | Every pair of thresholds tried by the joint allocation |
| `runs/`, `neural_runs/`, `annotated_runs/` | Settings, training time and checksums of each trained model |
