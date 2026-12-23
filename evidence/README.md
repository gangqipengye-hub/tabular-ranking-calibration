# Choosing Tabular Classifiers Under a Calibration Error Limit

[Release v1.9.0](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/tag/v1.9.0) · [Post hoc internal validation](../results/holdout/policies.csv) · [Paired decisions](../results/selection_costs/paired_choices.csv) · [Costs](../results/selection_costs/frontier_costs.csv) · [Fixed and refitted maps](../results/selection_costs/policies.csv) · [Observed scores](../evidence/BINARY_V1/scores.csv)

## A third task with disjoint survey serials

We carried the ECE limit of 0.004 from the Airlines and HIGGS analysis into **ACSIncome 2018**. We fixed the plan locally before acquiring the national file. We refit the seven classifiers with three training seeds on CPU. Selection and evaluation each used 350,000 people. No survey serial crossed roles. We froze the choices before using evaluation outcomes for scoring.

At the primary 20-bin limit, constrained selection chose LightGBM and selection by loss alone chose GPR-Net. Both missed the limit in evaluation (0.004188 and 0.005187). The added log loss was 0.000473. In the planned subset comparison, adding temperature-scaled TabularResNet left 721 pairs unchanged. A [post hoc breakdown](../results/acs/feasibility.csv) identifies 119 newly eligible attempts, with 117 passes and an extra loss of 0.003237 on average in that group.

[Results and denominators](../ACS_RESULTS.md) · [Protocol](../ACS_PROTOCOL.md) · [Reproduction guide](../ACS_REPLAY.md) · [Full-pool decisions](../results/acs/full_choices.csv) · [Paired subsets](../results/acs/paired.csv) · [Training records](../results/acs/training/) · [Numerical checks](../results/acs/audit.json)

**Check the new results offline.** In a working copy, run `python -B acs/check.py` with Python 3.11+ and NumPy. To regenerate the seven tables from grouped scores, run `python -B acs/summarize.py` and `python -B acs/feasibility.py`, then check again. The [separate CPU training path](../ACS_REPLAY.md#rebuild-from-public-microdata) starts from the US Census public file. The release excludes ACS person records, predictions, weights and membership masks.

The remainder of this guide documents the earlier Airlines and HIGGS analyses and the commands for rebuilding the combined release.

## Which observations supplied the selection sample?

The source mattered on HIGGS. For each of 5,000 test permutations we chose among seven raw classifiers on 200,000 rows. We compared selection on a subset of the other test half with selection on a subset of the original calibration partition. Both used **the same eligible evaluation samples**. We set an illustrative mean 15-bin ECE limit of 0.004 after inspecting the scores. The rates below use 9,997 matched directions. Each permutation supplied two directions, which stay together for the Monte Carlo errors.

| Selection rows from | Evaluation rows | Constrained | Loss only | Difference (pp) | Added log loss |
|:---|---:|---:|---:|---:|---:|
| Test half | 250,000 | 67.05% | 68.76% | −1.71 | 0.002136 |
| Test half | 200,000 | 57.92% | 54.70% | +3.22 | 0.002138 |
| Calibration partition | 250,000 | 73.97% | 68.76% | +5.21 | 0.000416 |
| Calibration partition | 200,000 | 60.97% | 54.70% | +6.27 | 0.000416 |

In both designs the two pass rates fell with the smaller evaluation sample. Their order reversed only with selection from the test pool. On Airlines the two rules agreed and passed throughout. These are retrospective comparisons with fixed fits. The two sources also differ in the rows available across permutations.

[Study plan](../POOL_PROTOCOL.md) · [Results, definitions and CPU replay](../POOL_RESULTS.md) · [All rates](../results/pools/cells.csv) · [Paired changes](../results/pools/changes.csv) · [Matched sources](../results/pools/sources.csv) · [All 41 limits](../results/pools/limits.csv)

**Quick check with Python and NumPy.** In a working copy of the release, run `python -B tools/pool_study.py` and then `python -B tools/check_pools.py`. The second program recalculates counts, paired differences and simulation errors from stored scores using a separate decision routine. Both run offline.

## What changes when selection uses all 250,000 rows of the opposite half?

On HIGGS we held both choices from 250,000 selection rows fixed. With 15 bins and a mean ECE limit of 0.004, the constrained choice passed less often on the full evaluation half and more often on its nested subset. Both pass rates fell. The comparison uses the same 9,997 eligible directions from 5,000 permutations. The limit and diagnostics were chosen after examining the data.

| Evaluation rows | Constrained | Loss only | Difference (pp) | Added log loss |
|---:|---:|---:|---:|---:|
| 250,000 | 67.80% | 68.76% | −0.96 | 0.000920 |
| 200,000 | 56.22% | 54.70% | +1.52 | 0.000921 |

[Figure 3](../figures/fig3_size.pdf) · [Matched cells](../results/validation/size_cells.csv) · [Paired differences](../results/validation/size_contrasts.csv) · [Starting partitions](../results/validation/parent_summary.csv) · [Full protocol and replay](../VALIDATION.md)

On the **original 1,000 splits**, the 20-bin result with seven raw HIGGS classifiers was +1.6 percentage points for selection on mean scores. [Selecting and evaluating within each seed](../results/validation/policies.csv) gave +4.8, −16.1 and +4.4 points. [Removing temperature-scaled TabularResNet](../results/validation/substitutions.csv) from the full pool left 568 constrained passes and 550 loss-only passes. With it, both rules passed on all 1,000 original evaluation halves. The result depends on the candidates and evaluation sample.

**Recheck the size comparison.** In a working copy of the repository or analysis ZIP, run `python -B tools/validation.py` and `python -B tools/check_validation.py` with NumPy. There is no training or network access in these commands. [Run the full CPU pipeline](#rebuild-all-cpu-outputs) to regenerate the original analyses, tables and plots. Use [the protocol](../VALIDATION.md) for row-level replay and the separate [ranking supplement](../paper/rankings.pdf) for the earlier pair and refit results.

## Which classifier meets the limit at the lowest loss?

We evaluate seven classifiers on each of two 500,000-row test sets. We average the three seed-specific values of each metric before comparing candidates. We select the lowest mean natural-log loss among those with mean positive-class expected calibration error (ECE) at or below the limit. The illustrative limit of 0.004 was chosen after looking at the scores. These results describe repeated evaluations of stored predictions. They do not estimate future performance after selection.

Among uncalibrated HIGGS classifiers, **15 and 20 equal-width bins give different choices on 265 of 1,000 paired test resamples**. In 177 only the 20-bin choice changes, in 12 only the 15-bin choice changes, and in 76 both switch to different replacements. The difference in marginal switch counts is only 165. Compare the [four cells](../results/selection_costs/bin_agreement.csv) with the [draw-level decisions](../results/selection_costs/paired_choices.csv).

| HIGGS grid | Frontier membership relative to original | Changes / draws | Median extra log loss when switching |
| --- | --- | ---: | ---: |
| 15 bins | Same | 223 / 824 | 0.002275 |
| 15 bins | Different | 53 / 176 | 0.002230 |
| 20 bins | Same | 340 / 702 | 0.002286 |
| 20 bins | Different | 101 / 298 | 0.012664 |

* **Cost on the same rows.** Raw TabularResNet has the lowest mean loss on all 1,000 draws. With 20 bins it exceeds the limit 441 times. On those draws the median increase in loss over TabularResNet is 0.002324 and the median decrease in ECE is 0.000695. The two medians are computed separately. [Switch records](../results/selection_costs/switches.csv) include both scores and the replacement. Table 3A uses all draws. In Table 3B, 460 draws with 20 bins retain both leaders at all three seeds and by mean score. Among those, 211 of 347 switch on an unchanged frontier and 58 of 113 retain the original choice on a changed frontier.
* **Distance to the limit.** With predictions and bins fixed, taking absolute values of bin errors raises or preserves the conditional bootstrap expectation of ECE. The [mean shift](../results/selection_costs/ece_shift.csv) for raw TabularResNet with 20 bins is 0.000392, 88.0% of its original distance to the limit. This ratio does not attribute switches to bias. The [41 limits](../results/selection_costs/limits.csv) include counts of draws where no candidate qualifies. The [intervals](../results/selection_costs/intervals.csv) use an inclusive lower endpoint and exclude the first limit at which a lower-loss rival qualifies.
* **Changing the candidate set.** Among 21 HIGGS candidates (raw, temperature-scaled and isotonic outputs of each classifier), temperature-scaled TabularResNet is selected in all 1,000 draws on both grids with fixed maps. Refit both maps on shared calibration resamples and it is selected 999 times with 15 bins and 998 times with 20 bins. [Two draws](../results/selection_costs/refit_exceptions.csv) account for the 20-bin exceptions. Draw 105 selects raw TabularResNet. Draw 819 selects raw PLRResNet.
* **Changing the output or the classifier.** [Per-draw choices](../results/selection_costs/choices.csv) give the mean-score decision and each seed separately. With fixed maps and 20 bins the three individual HIGGS decisions change in 7, 2 and 6 draws. On Airlines with 15 bins all changes among 21 candidates concern the output of GPR-Net (433 fixed and 630 refitted). Seven raw candidates alone give no switches on Airlines.

## What happens on rows withheld from selection?

**Post hoc internal validation.** The limit of 0.004 was set after the original test scores were known. Each of 1,000 permutations per task divides 500,000 original test rows equally into selection and evaluation halves. On the first half choose the candidate with minimum mean log loss subject to the ECE limit. Also choose by loss alone from the same candidates. Score those choices on the second half. Keep all predictions and calibration maps fixed, and average metrics over the three fits. No fallback if the constrained rule has no eligible candidate.

| Task | Candidates | Bins | Mean loss, constrained | Mean loss, loss only | Passes, constrained | Passes, loss only |
|---|---:|---:|---:|---:|---:|---:|
| HIGGS | 7 raw | 15 | 0.447938 | 0.447059 | 669 | 684 |
| HIGGS | 7 raw | 20 | 0.449301 | 0.447059 | 566 | 550 |
| HIGGS | 21 | 15 | 0.447003 | 0.447003 | 1,000 | 1,000 |
| HIGGS | 21 | 20 | 0.447006 | 0.447003 | 1,000 | 1,000 |
| Airlines | 7 raw | 15 or 20 | 0.408253 | 0.408253 | 1,000 | 1,000 |
| Airlines | 21 | 15 or 20 | 0.408253 | 0.408253 | 1,000 | 1,000 |

Each row reports evaluation outcomes on 1,000 matched splits per grid. Differences are calculated before rounding to six decimals. With 20 bins on raw HIGGS outputs, 65 switches turned a failure into a pass and 49 went the other way. The extra log loss averaged 0.002243 over all splits. With 15 bins the corresponding counts were 2 and 17 and the extra loss was 0.000879. The 20-bin result changed direction at other limits. See [Figure 2](../figures/fig2_holdout.pdf), [the 41 limits](../results/holdout/limits.csv) and [all policies](../results/holdout/policies.csv).

Selection and evaluation are disjoint within a split. Across splits rows recur, and the two halves have complementary signed bin errors. These frequencies describe the recorded fits and rows. The datasets and cutoff were already examined, so this is internal evidence only. The [protocol](../HOLDOUT_PROTOCOL.md) includes a second design using fixed pools and 200,000 observations per side. No row changes roles within a direction. For raw HIGGS with 20 bins, A to B gave 721 passes among 996 choices and 1,000 attempts. Loss alone gave 253 on the same 996 pairs, 254 overall. B to A gave 734 versus 273 on 1,000 pairs. Changing the pools also changes evaluation size and case mix. Do not pool these contrasts.

A later [original-partition check](../RAW_CHECK.md) uses the 250,000 original calibration rows to choose only among raw outputs and all 500,000 test rows for evaluation. The raw classifiers did not use calibration outcomes for training or stopping. Calibrated candidates are excluded because their maps used these outcomes. This yields [one decision per task and grid](../results/holdout/raw_partition.csv), without a repeated-split pass rate.

### Reproduce the validation

The following commands run from a working copy of the release with the CPU dependencies listed below. The first seven use bundled scores and NumPy. Skip directly to the [split records](../results/holdout/selections.csv) to inspect individual decisions.

```text
python -B tools/holdout.py
python -B tools/raw_partition.py
python -B tools/check_choices.py
python -B tools/validation.py
python -B tools/check_validation.py
python -B tools/pool_study.py
python -B tools/check_pools.py
python -B tools/make_tables.py
python -B figures/holdout.py
python -B figures/size.py
```

To reconstruct the inputs from the unchanged [v1.2.0 original outputs](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/download/v1.2.0/row_outputs.zip), keep the intact ZIP in the parent directory. Run these commands first in a separate copy. Use Python 3.11 or newer, NumPy, SciPy and a C++17 g++ compiler on PATH. The scoring routine uses a 500 MB assignment array plus work buffers. Lower the worker count for less memory use. No training or GPU is needed.

```text
python -B tools/replay_holdout.py ../row_outputs.zip --workers 3
python -B tools/check_holdout.py ../row_outputs.zip
python -B tools/raw_partition.py ../row_outputs.zip
```

The replay verifies the ZIP, individual NPZ inputs and partitions, and regenerates two score arrays and [design metadata](../results/holdout/design.json). The second command independently checks 4,000 masks and recalculates 2,520 score triples from explicit row slices. The last one recomputes the [84 original-partition score triples](../results/holdout/raw_partition_scores.csv) from calibration logits and test probabilities. Then follow [the size replay](../VALIDATION.md) and [the selection-source replay](../POOL_RESULTS.md) if rebuilding every validation array. Run the seven scoring and checking commands above before regenerating the tables. Small platform-dependent floating-point differences are possible. Keep all rows in stored order.

### File conventions

* Under [results/holdout](../results/holdout), each `*_scores.npy` array has axes design (halves, fixed pools), split (1,000), side (A, B), training seed (42, 102, 202), candidate (21) and metric (natural-log loss, 15-bin ECE, 20-bin ECE). Candidate order is given in design.json. For halves A selects and B evaluates. For fixed pools use both directions separately. The fixed pools are halves of [split 1](../results/holdout/first_split.csv).
* In selections.csv, `s` means selection and `e` evaluation (V in the article). A `base` suffix denotes the loss-only comparison. A missing decision is recorded as `none` with blank scores. In policies.csv, `pass_given_selected` divides by the number of eligible selections and `pass_per_attempt` divides by all attempts. Paired differences are constrained minus loss only. The [choice counts](../results/holdout/choice_counts.csv) include missing decisions. The [fit-specific checks](../results/holdout/per_fit_checks.csv) evaluate the same mean-selected candidate separately at each seed.
* [Grid comparisons](../results/holdout/grid_comparisons.csv) take 20 bins first and 15 second, then evaluate both choices on each grid. [Candidate set comparisons](../results/holdout/candidate_sets.csv) take 21 first and seven second on the indicated grid. Both use the intersection of feasible splits. The [independent audit](../tools/check_choices.py) sorts by selection loss and checks the first eligible candidate, matched scores, counts and denominators against the CSVs for all 344,000 constrained decisions.

## Fast CPU replay of the bootstrap results

From the release root, run `python -B tools/decision_costs.py`, `python -B tools/make_tables.py` and `python -B figures/choice.py` with the CPU packages below. The first command rebuilds all ten CSVs in [results/selection_costs](../results/selection_costs) from score arrays. The next two regenerate the manuscript table macros and [Figure 1](../figures/fig1_choice.pdf). Copies of the other input tables are included in the release. To rebuild all intermediate tables and figures, use the longer command list below.

In `results/choices`, `higgs_ece20.npy` holds fixed-map scores and `higgs_refit_ece20.npy` holds refitted-map scores. Each has shape (1001, 3, 21). Row 0 gives the observed sample, followed by common draws 1 to 1,000. Seed order is 42, 102, 202. Candidates are grouped by output (raw, temperature, isotonic), then XGBoost, LightGBM, CatBoost, TabularMLP, TabularResNet, PLRResNet and GPR-Net. The arrays share the observed scores and all raw columns. Mean scores are rounded to 12 decimal places for comparison. The three prediction vectors are never pooled.

## Choose your starting point

**CPU analysis.** Clone this repository at tag `v1.9.0` or extract [reproducibility.zip](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/download/v1.9.0/reproducibility.zip) into its own directory. This supplies the ACS aggregate scores and decisions, the original observed scores, 126 original score arrays, two HIGGS 20-bin ECE arrays and seven internal validation arrays, analysis code, original source, tables and plots. Run the CPU commands below in a working copy. No training or feature downloads are needed for this path.

**Row-level replay for Airlines and HIGGS.** Download [row_outputs.zip](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/download/v1.2.0/row_outputs.zip) separately for the 80 original NPZ files, including labels, split indices, logits, probabilities and fold outputs. This is the unchanged v1.2.0 asset, SHA-256 `24345fe3e9e4e669d7a2cd927a9bd057249ef025fd906aaf1fe0aeca09342fd1`. The v1.9.0 release lists both ZIP hashes in one checksum file. The raw feature matrices and trained weights are excluded.

1. Keep the [release checksum file](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/download/v1.9.0/SHA256SUMS.txt) alongside the downloaded ZIPs. Before extraction verify the two ZIP hashes with `sha256sum -c SHA256SUMS.txt` from the download directory, or compare the hashes using `Get-FileHash` in PowerShell.
2. Use a separate analysis directory. Each ZIP also contains its own file called `SHA256SUMS.txt`. Keep all three manifests separate. From the analysis root, verify the analysis contents before regeneration. Run `python -B tools/package_rows.py --verify row_outputs.zip` after placing the intact row ZIP there.
3. For the original from-row replay, extract **only** the `original_npz/` subtree of the row archive into that directory. Keep the intact ZIP for the edge and binning checks. See [the row-level guide](../ROW_OUTPUTS.md). Use copies because the analysis commands regenerate derived files.

**Independent training.** The [source snapshot](../evidence/BINARY_V1/source) and [archived notebook](../evidence/A100_source.zip) retain two historical HIGGS filename errors. Use the corrected entry point below to start from an empty cache. Keep the archived source intact for CPU replay.

```text
python -B tools/prepare_training.py --check-only
python -B tools/prepare_training.py ../fresh-training
```

These commands use the Python standard library. They check four original modules, all six ordered HIGGS filenames and their recorded hashes against the [resolution record](../evidence/BINARY_V1/higgs_resolution.json). They place [the corrected loader](../evidence/corrected_data_pipeline.py) only in a new directory. These offline checks do not download the shards or verify the remote payloads. The training loader verifies the actual file digests at download time.

### Optional full training on an A100 for Airlines and HIGGS

The [full runner](../evidence/BINARY_V1/source/run.py) checks that CUDA device 0 is an NVIDIA A100, that PyTorch can use CUDA and that XGBoost version 2 or newer was built with CUDA. Use a separate environment with PyArrow, huggingface-hub and all packages in the staged requirements.txt. See the [recorded versions](../evidence/BINARY_V1/versions.json). The runner requires at least 8 GiB free on the cache volume. Allow additional working and output space. Check the staged entry point with `python -B ../fresh-training/run.py --help`.

These optional commands download data and train models. They are excluded from CPU replay. Use one command only after preparing a new training directory from the analysis root.

**A100 host without /content.** The following example uses sibling directories on local storage.

```text
python -B ../fresh-training/run.py --mode fit --out ../fresh-training/output --cache ../fresh-training/cache
```

**Colab or any host with /content.** If /content exists, the runner checks that /content/drive is a mount point, /content/drive/MyDrive exists and the output directory is below MyDrive. On Colab, mount Drive first. Starting from /content/analysis with the training copy at /content/fresh-training, choose new output and cache paths for this run.

```text
python -B /content/fresh-training/run.py --mode fit --out /content/drive/MyDrive/tabular-v150-new-run --cache /content/tabular-v150-cache
```

Compare the downloaded Airlines file SHA-256 against [the input digest](../ROW_OUTPUTS.md) and the resulting partition identifiers against the archived records before comparing any new scores. Keep new predictions and checksums separate. The original fits used an A100 and CPU LightGBM. The staging and CPU analysis paths were checked in this revision. Full training was not repeated. Different hardware or library versions can change results.

## Sources and environments

The Airlines source is [OpenML 42728](https://www.openml.org/d/42728) (CC0, US Bureau of Transportation Statistics records). The executable label is `DepDelay >= 15` with no unit conversion. The source descriptions differ on units, as detailed in [ROW_OUTPUTS.md](../ROW_OUTPUTS.md). D. Whiteson deposited [UCI HIGGS](https://doi.org/10.24432/C5V312) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original study was by P. Baldi, P. Sadowski and D. Whiteson. We used the [pinned Parquet snapshot](https://huggingface.co/datasets/jxie/higgs/tree/d53733cf80e5059f189f38c1b542d581377629a0), partitioned the observations and derived model outputs. The stated terms apply to the respective source data.

The original environment used NumPy 2.4.6 and scikit-learn 1.6.1. The [CPU replay environment](../evidence/cpu_versions.json) used NumPy 2.3.5 and scikit-learn 1.9.1. Both used SciPy 1.16.3. All commands below assume the analysis root as the working directory.

## Rebuild the article tables, plots and numerical diagnostics

### Rebuild the score-based CPU outputs

Run these commands from the archive root in the same Python environment as the first analysis. See evidence/cpu_versions.json. Python 3.13, NumPy 2.3.5, SciPy 1.16.3, scikit-learn 1.9.1 and Matplotlib 3.11.2 were used for the analysis and figures. Use Python without the -O flag because these checks rely on assertions.

```sh
python -B acs/summarize.py
python -B acs/feasibility.py
python -B acs/check.py
python -B evidence/audit_session.py
python -B evidence/tabulate_results.py evidence/BINARY_V1
python -B tools/check_history.py
python -B tools/boundary_scan.py
python -B tools/set_recurrence.py
python -B tools/audit_review.py
python -B tools/joint_summary.py
python -B tools/validate_reference.py
python -B tools/independent_joint.py
python -B tools/selection.py
python -B tools/frontier.py
python -B tools/aggregate_scores.py
python -B tools/selection_geometry.py
python -B tools/decision_checks.py
python -B tools/choice_stability.py
python -B tools/decision_costs.py
python -B tools/holdout.py
python -B tools/raw_partition.py
python -B tools/check_choices.py
python -B tools/validation.py
python -B tools/check_validation.py
python -B tools/pool_study.py
python -B tools/check_pools.py
python -B tools/make_tables.py
python -B figures/primary.py
python -B figures/contrasts.py
python -B figures/selection.py
python -B figures/choice.py
python -B figures/holdout.py
python -B figures/size.py
```

The independent check recomputes paired counts from 126 score arrays and writes its audit to qa/independent_joint.json. It also compares the accelerated scores with 46 reference calculations. A check of equal counts with different memberships uses the number in the same column of joint_contrasts.csv minus the number of unchanged sets (1,000 minus changed_sets). Identical sets necessarily have the same size.

The audit_session report refers to the archived training summary. The later bootstrap files are separate. The original 1,000 paired draws per training seed are in evidence/BINARY_V1/TASK/SEED/rank_draws.npz. Test multiplicities in that analysis were shared across models and maps within a training seed. Its seed-specific draws must not be aligned across training seeds. The set-level overlap, within-seed directional retention, counting arguments and constant controls are rebuilt by audit_review.py. The constants in the two post-hoc comparisons are the analytic full-calibration optima for these two tasks.

## Choosing among frontier members

[decision_checks.py](../tools/decision_checks.py) regenerates nine CSVs in results/decisions from the score arrays and archived 20-bin means. To rebuild those means from individual predictions, follow the binning instructions below and rerun the decision script.

* [15-bin entries](../results/decisions/raw15_summary.csv) and [per-entry results](../results/decisions/raw15_entry_diagnostics.csv) distinguish 223 draws from 271 individual entries of TabularMLP. A positive linear weight could make it optimal in seven entries in five draws. With mean scores, one of 48 entries met this criterion. [Leader screens](../results/decisions/higgs_seed_screens.csv) show how the denominators change when conditioning on just one fit.
* [20-bin bounds](../results/decisions/mean_only20_linear_bounds.csv) use the original scores (row 0) and the seven mean-only entries. No positive weight on ECE alongside unit weight on log loss selected TabularMLP in these seven draws. Minimizing mean loss under a post hoc mean ECE cap of 0.004 selected TabularMLP in draws 588, 716 and 986. We chose the cap to illustrate a decision after inspecting the scores.
* [21 candidates](../results/decisions/pipelines_review.csv) and [398 eligible mean-score draws](../results/decisions/pipelines_draws.csv) allow raw, temperature-scaled and isotonic versions to compete. On Airlines, 114 of 119 eligible draws changed the frontier, including 109 changes to calibration options alone. All eight changes in 279 eligible HIGGS draws involved calibration options alone. Eligibility depends on the expanded candidate set.
* [Supplementary Figure S1a observations](../results/decisions/figure3a_cases.csv), [pair identities](../results/decisions/pair_units.csv) and [descriptive correlations](../results/decisions/pair_correlations.csv) distinguish 37 cases from 16 unordered pairs. The 30 Airlines and seven HIGGS cases share models and test rows. [Within-seed counts](../results/joint_direction.csv) and [shared-draw counts and gaps](../results/selection/direction.csv) include the illustrative cases in Table 9.

### Replaying the decision rule

[choice_stability.py](../tools/choice_stability.py) rebuilds the six CSVs in [results/choices](../results/choices/) from the score arrays, including [higgs_ece20.npy](../results/choices/higgs_ece20.npy). Its axes are original sample followed by draws 1 through 1,000, seeds 42, 102 and 202, then raw, temperature-scaled and isotonic blocks of seven models in the order in [selection_geometry.py](../tools/selection_geometry.py). Use the row archive commands below to regenerate this array.

* [Draws](../results/choices/draws.csv) records both choices and the membership indicators. Row 0 on each grid is the original sample. The [summary](../results/choices/summary.csv) uses all draws, the raw leader filter, the seven mean-only frontier changes with 20 bins, and separate filters based on the expanded candidates. The 460 draws used in Table 3B are selected among the raw classifiers. Requiring only the two mean-score leaders among the 21 to stay first instead gives 369 draws for 20 bins.
* [Candidate scores](../results/choices/examples.csv) covers the original sample and the seven 20-bin cases. Although all three individual frontiers stayed fixed in those draws, the choices at each seed changed. At limits of 0.00392, 0.00400, 0.00401 and 0.00420, [TabularMLP was selected](../results/choices/thresholds.csv) by mean loss in 4, 3, 2 and 0 of these seven draws.
* [Refitting checks](../results/choices/switches.csv) count changes in the 15-bin ECE leader on both tasks using the archived refits. For the same two classifiers, requiring opposite leads greater than 0.001 before and after isotonic refitting leaves 14 of 2,097 switches on Airlines and 51 of 2,035 on HIGGS. The threshold is descriptive.

## Figures

[Figure 1](../figures/fig1_choice.pdf) shows selection intervals, changes as a function of the limit, and the cost of meeting the limit on HIGGS. [Figure 2](../figures/fig2_holdout.pdf) marks paired simulation errors at the focal limit. [Figure 3](../figures/fig3_size.pdf) compares matched sample sizes. Appendix A has [A.1](../figures/figA1_prior.pdf), [A.2](../figures/figA2_score_changes.pdf) and [A.3](../figures/figA3_cancellation.pdf). The original [score plot](../figures/supplement_scores.pdf) and [leader frequencies](../figures/supplement_leaders.pdf) are included as separate figures.

[Supplementary Figure S1a](../figures/supplement_rankings.pdf) uses common scales across tasks and labels overlapping full-retention cases. Figure A.3a gives signed errors for bins 10 through 15. A dash marks an empty bin.

The three circles per entry in the [supplementary pair plot](../figures/supplement_pairs.pdf) give the individual seed outcomes in the order 42, 102 and 202. The extra counts in Figure A.2 enumerate points with lower ECE and higher log loss. Both are derived from the original observations. The plotting code uses the STIXGeneral face bundled with Matplotlib and a common style in figures/plot_style.py. The visual checks drew on the scientific-visualization workflow in [Kassis et al. (2026), Scientific Agent Skills](https://arxiv.org/abs/2609.00065).

## Reproduce the aggregation and binning checks

[aggregate_scores.py](../tools/aggregate_scores.py) reconstructs frontiers by ranking individual fits and by ranking the arithmetic means of log loss and ECE across seeds. Averaging precedes rounding to 12 decimals. It never pools predicted probabilities. Each rule compares a resampled frontier with its own original frontier. A draw qualifies under a rule only when both original metric leaders remain first. For individual fits this must hold at all three seeds. A change at any one seed is counted once per draw.

* [selection_geometry.py](../tools/selection_geometry.py) uses direct pairwise dominance to check all six settings. [The rank table](../results/robustness/table_b2_geometry.csv) distinguishes the three shared mean-score winners and one fixed runner-up from rankings where an additional model could enter. [Matched rates](../results/robustness/higgs_matched_rules.csv) count changes among the same 599 draws. [The cross-tabulation](../results/robustness/higgs_count_cross_tab.csv) shows how often each number of affected seeds coincided with a change after averaging. The 1,797 seed–draw combinations are dependent.
* [cross_grid.py](../tools/cross_grid.py) uses the original probabilities and labels to compare frontiers on the same draws for each rule. The code reconstructs all 1,000 draws including all 91 eligible draws with unchanged individual frontiers under 20 bins. For those 91, it independently sums errors directly within the 20 bins. The file [mean_only_20.csv](../results/robustness/mean_only_20.csv) uses draw 0 for the observed sample, then one-based resample identifiers. The seven rows are 71, 588, 611, 716, 740, 886 and 986. Draws 716 and 986 also meet the screen for all five grids. Membership lists use model index order. The columns independent_mean_eligible and independent_mean_changes in [cross_grid.csv](../results/robustness/cross_grid.csv) always refer to the full set of 1,000 draws screened by mean scores alone.
* [six_conditions.csv](../results/robustness/six_conditions.csv) gives separate and joint denominators. [higgs_matched.csv](../results/robustness/higgs_matched.csv) cross-tabulates the two change indicators on the same draws. [higgs_eligible.csv](../results/robustness/higgs_eligible.csv) uses zero-based draw indices.
* [switches.csv](../results/robustness/switches.csv) counts ECE leader changes after recalibration, both per fit and by mean score. The new and old leaders are compared using the refitted maps on the same test draw.
* [bin_sensitivity.py](../tools/bin_sensitivity.py) checks 21 HIGGS raw predictors against stored labels, hashes and the 1,000 shared test draws. It checks each row's bin assignment against direct grouping on each grid. Signed errors from 60 fine bins are added before taking absolute values. The 15-bin calculation is checked against all 21,000 saved ECE values. Log loss stays fixed across grids.
* [seed_subsets.csv](../results/robustness/seed_subsets.csv) rescreens retained seeds. [bins_draws.csv](../results/robustness/bins_draws.csv) uses one-based draw numbers. [bins_common.csv](../results/robustness/bins_common.csv) compares the 243 draws eligible on all grids, with each grid's own observed frontier.

The score-only workflow above reads the archived grid results. To regenerate those results from the intact row archive, run the following commands with Python 3.13, NumPy and g++ with C++17 support. The temporary weight file uses about 500 MB.

```sh
python -B tools/bin_sensitivity.py row_outputs.zip
python -B tools/cross_grid.py row_outputs.zip
python -B tools/aggregate_scores.py
python -B tools/selection_geometry.py
python -B tools/decision_checks.py
python -B tools/choice_stability.py --rows row_outputs.zip
python -B tools/replay_refit20.py row_outputs.zip --workers 3
python -B tools/check_refit_examples.py row_outputs.zip
python -B tools/decision_costs.py
python -B tools/holdout.py
python -B tools/raw_partition.py
python -B tools/check_choices.py
python -B tools/validation.py
python -B tools/check_validation.py
python -B tools/pool_study.py
python -B tools/check_pools.py
python -B tools/make_tables.py
python -B figures/choice.py
python -B figures/holdout.py
python -B figures/size.py
```

For a separate check from the original probabilities, run `python -B tools/check_fixed_decisions.py row_outputs.zip --workers 3`. This optional command uses NumPy and Numba (tested with 0.62.1). It checks the split indices, recomputes 126,126 fixed-map evaluations and compares all mean-score frontiers and choices at 0.004 for 7 and 21 candidates. See [per-candidate maximum discrepancies](../results/fixed_replay.csv).

The 20-bin refit replay also uses SciPy and a C++17 compiler named g++. It holds about 750 MB of verified multiplicities plus working memory. Reduce the worker count to one if needed. It reuses the 21,000 archived temperature fits, applies them to the logits, and reconstructs 21,000 weighted isotonic fits on calibration rows. It checks all corresponding 15-bin ECEs against the archive before saving the 20-bin array. The exception check uses scikit-learn isotonic regression with explicit row repetitions on draws 105 and 819 and compares loss, ECE15 and ECE20 for all 126 seed-candidate-draw combinations. To reconstruct the original temperature fits as well, run the joint sensitivity replay below first.

## Follow the pairwise choices and the effect of refitting

The first command sequence regenerates ten tables in results/selection and Supplementary Figure S1. The earlier plot of leader frequencies is available in figures/supplement_leaders.pdf. The seven candidates in array order are XGBoost, LightGBM, CatBoost, TabularMLP, TabularResNet, PLRResNet and GPR-Net. Comparisons use scores rounded to 12 decimals.

- direction.csv gives the 37 original and 20 refit comparisons. Each count uses 1,000 shared draws and requires the stated event at all three training seeds. The margin filters are exploratory. association.csv gives descriptive rank correlations over the 37 overlapping cases. The standardized gap uses the same draws as the retention count.
- frontiers.csv, dominators.csv and higgs_temperature.csv show the observed rankings, the other candidates that can dominate either member of a pair and the two illustrative temperature comparisons. A draw can have more than one dominating candidate. ece_shift.csv summarizes how conditional mean errors differ from the observed errors.
- leader_switches.csv, switches_by_seed.csv, leave_one_out.csv and differences.csv compare the original and refitted maps on matching test draws. Gap summaries condition on a switch. Each measurement uses the two relevant leaders scored under the same map regime. The Monte Carlo standard errors use the 1,000 shared draw indices as blocks.

The eleventh file, edge_checks.csv, requires the separate row archive. Pass the path of the intact row_outputs.zip to check_edges.py even if the NPZ files have also been extracted. The script repeats each of the 322 isotonic ECE calculations where the two numerical implementations differed by more than 1e-10. Its draw indices start at zero. The separate 46 reference comparisons cover draw 0 for the 42 fitted candidates and draws 499 and 999 for GPR-Net at seed 102 on each task. Both checks use targeted cases.

## Reconstruct the frontier at each seed

The command python -B tools/frontier.py reads scores.csv and the 126 draw arrays. It compares every candidate directly against its competitors and checks that sorting by log loss and taking record-low ECE gives exactly the same frontier. The ten CSVs under results/frontier are post-hoc analyses. The inputs.sha256 file covers the original score table and all 126 arrays.

- four_pairs.csv and stable_leaders.csv distinguish retaining pairwise choices from retaining the full set of winners. A stable draw retains both original leaders at each of three seeds. A change means the frontier differs from its observed membership at the same seed for one or more seeds. The six task and calibration settings are all reported.
- higgs_draws.csv contains 1,000 rows, indexed from zero, for uncalibrated HIGGS. The columns Res_GPR_pair and both_original_leaders identify the 905 and 599 draws, respectively. Among the latter, PLR_off_seeds and MLP_on_seeds list departures and entries. A blank field means the event did not occur. A draw can have both events at different seeds. Of these 599 draws, 250 have neither event, 126 only a departure, 156 only an entry and 67 both.
- margins.csv supplies the appendix table. For each affected candidate compare its ECE with the lowest ECE achieved by a classifier with strictly lower loss at the same seed. An exit has a positive excess and an entry has a positive advantage. Take the maximum positive margin over the affected seeds and, for the combined row, both types of change. Count each seed only once per draw in this row. Quantities are calculated from scores ranked at 12 decimal places. The thresholds are descriptive.
- dominance.csv, by_seed.csv and omit_seed.csv describe departures and the impact of omitting one training seed. In omit_seed.csv the pairwise eligibility criterion is reevaluated for each retained pair of seeds.
- same_winner.csv compares refits in the seed and draw combinations with a common initial ECE leader under both methods. The 3,000 combinations are dependent. pipelines.csv and pipelines_joint.csv allow all 21 classifier and probability-setting combinations with the original maps held fixed. This comparison changes the available options only.

## Recompute the two joint sensitivity analyses from raw row outputs

For the full joint replay, start from another fresh analysis copy with only the original_npz/ subtree extracted from the row ZIP and move the two task folders under results to a separate reference directory, leaving the rest of results intact. This is essential for a fresh computation because the score scripts resume completed model files. The sampler writes approximately 1.5 GB of temporary arrays under qa/weights. Use a C++17 compiler available as g++ (validated with GCC 15.1.0, MinGW-w64 x86-64 on Windows). Run scripts from the root in this order.

```sh
python -B tools/prepare_weights.py
python -B tools/fixed_scores.py original_npz
python -B tools/refit_scores.py original_npz
python -B tools/isotonic_replay.py original_npz
python -B tools/refit_reference.py original_npz --scoring evidence/BINARY_V1/source/scoring.py
python -B tools/validate_reference.py
python -B tools/joint_summary.py
python -B tools/selection.py
python -B tools/frontier.py
python -B tools/check_edges.py row_outputs.zip
python -B tools/sensitivity.py --raw original_npz
```

1. The sampler saves 1,000 rows of multiplicities for each independent stream. Test streams use 26011 (Airlines) and 26012 (HIGGS). Calibration streams use 26021 and 26022. Each draw has exactly 500,000 test cases and 250,000 calibration cases with replacement. Within a task the same weight vector is used across seeds, models and methods. The two analyses share test weights. There are 2,000 task-specific paired draw indices, not two independent sets of test replicates.
2. Each TASK/SEED/MODEL_fixed.npy contains 1,000 rows with pairs of log loss and 15-bin ECE, in raw, temperature and isotonic order. Each corresponding MODEL_refit.npy contains pairs for the refitted temperature and isotonic maps, followed by the fitted temperature. The two isotonic columns in MODEL_refit.npy are an integer-pooling sensitivity analysis. The primary isotonic values come from MODEL_iso_scipy.npy (log loss, ECE, number of fitted levels within numerical tolerance of internal cuts). This second calculation uses the SciPy PAV implementation of the reference scikit-learn version for every draw. Tiny rounding differences in a common probability exactly on a cut can change bin membership. results/pav_sensitivity.csv quantifies the effect. Training parameters remain fixed. The seven models define 21 pairs. The extra prior is kept outside the joint ranking analyses.
3. The refit code uses integer multiplicities, solves the bounded convex loss in inverse temperature using safeguarded Newton steps, and fits weighted isotonic regression with pooled adjacent violators. It treats equal inputs jointly, uses linear interpolation between adjacent blocks and clips the fitted map outside its domain. The temperature bound is the same as the original log-temperature interval. The original fit initializes the optimizer. The scoring grid and probability clipping follow the original experiment. On 46 selected model-draw combinations, the independent scorer explicitly repeats calibration rows and reruns the archived scoring routines under the CPU versions of SciPy and scikit-learn. The maximum absolute differences for 10 scores and temperature appear in results/validation.json. Small solver and floating-point differences are expected.
4. joint_summary.csv reports the size of the intersection of undirected reversals over all three training seeds in each draw. Its quantiles are empirical order statistics. The exact column counts complete matches of the observed three-seed intersection. joint_pairs.csv also tracks pairs for which all seeds reproduce the observed metric-specific choices. Only interpret same_direction_as_observed for pairs with observed_common equal to 1. joint_contrasts.csv reports within-draw changes in intersection size. Its changed_leaders column counts changed ECE leader sets over 3,000 seed-draw comparisons, not independent samples. joint_leaders.csv tracks each seed's own observed ECE and log loss leaders. None of these statistics estimates variation under a new training split.
5. sensitivity.py is a separate diagnostic using the original predictions. It prints the tie-splitting row-order comparisons and within-class resampling results on Airlines. Compare with results/sensitivity.json. Within-class resampling fixes class counts but does not preserve routes or dates. These samples are distinct from the joint studies.
6. The full reference tables include 546 original paired intervals. The two new analyses describe the conditional distribution of the count and changes under refitting. They do not add to this interval count.

## Original experiment and earlier evidence

For a full replay of the original independent-by-seed interval analysis, see the detailed instructions in the next sections. The original training scripts are provided for inspection. Re-training would generate new model outputs and different checksums. Do not pass newly trained arrays through the integrity gates for archived predictions. Use a distinct run directory and its own provenance manifest. Keep the resolved HIGGS shard naming and order documented below.

## 2. Recompute the paired bootstrap from the original NPZ files

Use a **new scratch directory** for every independent run. The driver reuses an existing `bootstrap_1000.json`. Starting from the packaged results tree would therefore skip resampling. The driver locates `Review_summary.zip` and `drive_checksums.json` one directory **above** its own location, regardless of the current working directory.

Arrange the original files under a separate input directory, here named `original_npz/`. Its immediate children must be `airlines/` and `higgs/`. Each contains one shared `rows.npz` and three seed directories (`42`, `102`, `202`). Each seed directory contains eight prediction files and `folds/fold0.npz` through `folds/fold4.npz`. Preserve the exact names in the inventory.

Save this example as `replay_cpu.py` in the working copy and run `python -B replay_cpu.py original_npz scratch`. The script refuses to reuse an existing scratch directory. It copies only the original NPZ inputs into `scratch/CPU_REPORT/BINARY_V1/` and lets the driver restore source files and metadata from the checked archive.

```python
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ref = Path("evidence")
source, scratch = map(Path, sys.argv[1:])
scratch.mkdir(exist_ok=False)
work = scratch / "CPU_REPORT"
work.mkdir()
root = work / "BINARY_V1"
for name in ("Review_summary.zip", "drive_checksums.json", "audit_session.py"):
    shutil.copyfile(ref / name, scratch / name)
for name in ("cpu_driver.py", "rank_replay.py", "clipping_check.py", "tabulate_results.py"):
    shutil.copyfile(ref / name, work / name)

def run(script, *args):
    subprocess.run([sys.executable, "-B", str(script), *map(str, args)], check=True)

run(scratch / "audit_session.py")
inventory = json.loads((scratch / "drive_checksums.json").read_bytes())
assert len(inventory) == 80
for path, size, digest, _ in inventory:
    dst = root / path
    assert root.resolve() in dst.resolve().parents
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / path, dst)
    assert dst.stat().st_size == size, path
    with dst.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == digest, path

run(work / "cpu_driver.py")
for dataset in ("airlines", "higgs"):
    for seed in (42, 102, 202):
        run(work / "rank_replay.py", root, dataset, seed)
run(work / "clipping_check.py", root)
run(work / "tabulate_results.py", root)
```

Expect `PASS 6/6` from the driver and one `PASS` per dataset and seed from the rank replay. If a worker fails, inspect `scratch/CPU_REPORT/<dataset>_<seed>.log`. The driver waits for 14 files of the expected sizes per group, including the shared rows file. Check the directory nesting and inventory first if it waits without starting a group.

The driver verifies row IDs and labels, the five folds and the hybrid's prior. It reconstructs the calibration maps from the saved logits, checks their probabilities against the saved values and scores the saved probabilities. It compares the resulting scores and rankings with the training archive. The rank replay uses the same draws, checks all 91 pairs of interval endpoints per group and saves `rank_stability.json` and `rank_draws.npz`. The clipping check varies the log-loss floor over `1e-15`, `1e-9` and `1e-6` while retaining the original ECE.

Compare the seven regenerated CSV files under `scratch/CPU_REPORT/BINARY_V1/` with their counterparts in `evidence/BINARY_V1/`. Check model names, seeds and counts exactly. Compare floating-point values numerically across platforms.

## 3. Interpret the outputs

Airlines and HIGGS each use disjoint training, stopping, calibration and test partitions shared across models. The 18 panels cover two tasks, three training seeds and three probability settings (raw, temperature scaling and isotonic regression). The seven ranked classifiers yield 21 pairs. The five-fold tree ensemble is a separate control. A reversal occurs when log loss and 15-bin equal-width expected calibration error (ECE) order a pair in opposite directions after rounding to 12 decimal places.

Each dataset and seed uses 1,000 ordinary paired draws of 500,000 test rows with replacement, using the random seed `9000 + training_seed`. All predictors and settings share the row multiplicities within a draw. The 95% percentile intervals are pointwise and conditional on the fitted models, calibration maps and fixed bin boundaries. They omit refitting, route or date clustering and adjustments for model selection or multiple comparisons.

- `paired_intervals.csv` gives ECE differences (A minus B). Each group contributes 69 within-setting 15-bin contrasts, six five-bin boundary contrasts and 16 calibrated-versus-raw contrasts.
- `panels.csv` fixes the observed runner-up and lowest-ECE model for each gap. Their interval includes zero in 17 of 18 panels. Each bootstrap draw ranks all seven classifiers afresh. The arrays `logloss` and `ece15` in `rank_draws.npz` have shape `(1000, 3, 8)` in draw, setting and predictor order. Read the `modes` and `models` arrays for labels.
- `overlap.csv` counts distinct reversed pairs across seeds. Raw Airlines has 13 reversals per seed and 12 pairs in common. After isotonic calibration, HIGGS has 7, 10 and 9 reversals in seed order, with no pair common to all three.

## 4. Source provenance and HIGGS correction

`A100_source.zip` preserves the initial training code. `BINARY_V1/source/` also contains the scheduler and the HIGGS cache resolver used in the session. The initial data loader transposed two filename suffixes. At the pinned revision, training shard `00002` ends in `084937299d5ac0ac.parquet` and `00003` ends in `ad8bd8bb815e7633.parquet`. The resolver verified all six original SHA-256 digests in the prescribed shard order. Use `BINARY_V1/higgs_resolution.json` for the actual filenames and digests.

`corrected_data_pipeline.py` changes only those two filenames for a separate training run. Keep the original source and protocol intact for the CPU replay. `historical_results.json` records the earlier experiments separately and supplies no input to this replay.
