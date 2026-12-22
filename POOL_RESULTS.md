# Comparing selection sources on identical evaluation rows

The [plan](POOL_PROTOCOL.md) describes a retrospective analysis using previously inspected predictions. We used seven raw classifiers and mean scores over seeds 42, 102 and 202. The calibration rows supplied one source of selection samples, so no output fitted to those rows was admitted. No new data, fits or external validation enter these comparisons. The goal is to describe what changes on these samples when the evaluation size or the source of selection rows changes.

## Reproduce Table 8

Use the analysis ZIP or tagged source tree in a working directory. Keep Python assertions enabled. NumPy is sufficient for the following steps.

```text
python -B tools/pool_study.py
python -B tools/check_pools.py
python -B tools/make_tables.py
```

Filter [cells.csv](results/pools/cells.csv) on `task=higgs`, `cap=0.00400`, `eligible=cross`. For each grid, the samples used by the two sources agree exactly on the evaluation side. Both rules choose on 200,000 rows. C minimizes log loss subject to the mean ECE limit, L minimizes loss alone. A pass requires mean ECE on the evaluation rows to meet the same limit under the same grid. A positive percentage-point difference favors C. A positive log-loss difference means C has higher loss. All differences use the matched direction counts before rounding.

| Bins | Selection source | Directions | Evaluation rows | Passes C / L | C − L (pp) | MCSE (pp) | C − L log loss |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 15 | Test half | 9,997 | 250,000 | 6,703 / 6,874 | −1.71 | 0.30 | 0.002136 |
| 15 | Test half | 9,997 | 200,000 | 5,790 / 5,468 | +3.22 | 0.47 | 0.002138 |
| 15 | Calibration partition | 9,997 | 250,000 | 7,395 / 6,874 | +5.21 | 0.22 | 0.000416 |
| 15 | Calibration partition | 9,997 | 200,000 | 6,095 / 5,468 | +6.27 | 0.27 | 0.000416 |
| 20 | Test half | 9,919 | 250,000 | 6,222 / 5,344 | +8.85 | 0.48 | 0.005058 |
| 20 | Test half | 9,919 | 200,000 | 4,969 / 3,476 | +15.05 | 0.64 | 0.005058 |
| 20 | Calibration partition | 9,919 | 250,000 | 7,112 / 5,344 | +17.82 | 0.39 | 0.001196 |
| 20 | Calibration partition | 9,919 | 200,000 | 5,023 / 3,476 | +15.60 | 0.44 | 0.001196 |

For 15 and 20 bins respectively, test-based selection failed to find a choice in 3 and 81 of 10,000 directions. The calibration subset always admitted a choice at this limit. Those same 3 and 81 directions are excluded for both sources. There is no fallback. On Airlines both rules agreed and passed on every direction at all 41 limits. Using all 250,000 original calibration rows gave identical choices under both rules at 0.004 on both tasks. Results evaluated on all 500,000 test rows are [separate](results/holdout/raw_partition_scores.csv).

## What changed

Shrinking the evaluation sample from 250,000 to its nested 200,000 rows changed the HIGGS pass-rate difference by +4.93 pp for test-based selection and +1.06 pp for calibration-based selection with 15 bins. The difference of changes, calibration minus test, is −3.87 pp (MCSE 0.36). For 20 bins the changes are +6.20 and −2.23 pp, giving −8.43 pp (MCSE 0.47). The 5,000 permutations are the simulation units. Each contains two evaluation directions. The same calibration selection is used twice in each permutation.

With 15 bins, selection on the opposite 200,000 test rows reversed the sign of the difference at 19 of the 41 limits. The count for the separate selection source was zero. For 20 bins those counts were 9 and zero. Adjacent limits are correlated. Changing sources changes the available selection rows and the dependence between selection and evaluation. Within each permutation a subset uses 80% of a half or of the calibration partition. Across permutations the test half changes within 500,000 rows while the original pool of 250,000 calibration rows stays fixed. The source comparison cannot isolate which factor explains the change.

### Link to Figure 3

For the four size combinations filter `source=test`, `eligible=common` at 0.004. With 250,000 selection rows and 15 bins the net count went from −96 to +152. Of these 248 additional net passes, 237 were due to the 2,941 comparisons where PLRResNet replaced TabularResNet. In those comparisons PLRResNet passes fell from 2,926 to 2,825 and TabularResNet passes fell from 2,879 to 2,541. The other substitutions contributed 9 (TabularMLP) and 2 (GPR-Net). Each is an accounting identity on matched directions. The constrained rule's absolute pass rate fell.

At this selection size the negative-to-positive change occurred at 28 consecutive limits for 15 bins (0.00389 through 0.00416) and at 14 limits for 20 bins. As an additional exploratory check beyond the plan, we required both test-based selection sizes to have a choice at the strictest limit and kept those directions throughout the range. The 15-bin count remained 28 on the same 9,983 directions.

## Files and denominators

- [cells.csv](results/pools/cells.csv) contains 3,280 rows. Each fixes task, bins, cap, source, selection size S, eligibility rule and evaluation size V. `no_choice` counts infeasible directions in this selection design before matching. `valid` includes all additional restrictions. `switched` compares C and L on those matched directions. All no-change cases count toward the mean, with paired difference zero.
- [changes.csv](results/pools/changes.csv) contains 1,640 paired changes, smaller V minus larger V with the same choices. Down denotes a pass becoming a failure, up the reverse. `change` equals C up minus C down minus L up plus L down.
- [substitutions.csv](results/pools/substitutions.csv) gives the 92 observed candidate pairs at 0.004 across designs, including identical choices, their pass counts and mean loss differences.
- [sources.csv](results/pools/sources.csv) gives 492 paired contrasts on `cross` directions, calibration selection minus test selection. In the third row per setting the two evaluation sizes are differenced within direction before taking this source contrast.
- [limits.csv](results/pools/limits.csv) summarizes signs on 41 limits for 40 task, grid, source, size and denominator combinations. Signs use integer net counts. A zero at either size does not count as a reversal.

`own` uses that design's feasible directions. `common` requires both test-based selection sizes to have a choice at the current cap. `window` holds this same intersection at 0.00380 fixed across limits. `cross` requires both sources to have a choice at 200,000 selection rows at the current cap. For all four, the Monte Carlo errors follow the [paired ratio calculation](VALIDATION.md), grouping the two directions of each permutation. This measures simulation precision conditional on the stored rows and classifiers.

## Regenerate the scores from predictions

Download the intact [original row archive](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/download/v1.2.0/row_outputs.zip) to the parent directory. Use a fresh analysis copy, Python 3.11 or newer, NumPy, SciPy and a C++17 g++ compiler. The first two steps below also check the historical holdout and regenerate the HIGGS nested and fixed-pool arrays. They can be skipped if the verified release arrays are in place.

```text
python -B tools/check_holdout.py ../row_outputs.zip
python -B tools/replay_validation.py ../row_outputs.zip --workers 4
python -B tools/replay_pools.py ../row_outputs.zip --workers 4
python -B tools/pool_study.py
python -B tools/check_pools.py
python -B tools/make_tables.py
```

To write the six new array and mask files elsewhere, add `--out replay` to the third command. Compare the files with [results/pools](results/pools) before replacing any input. The summarizer and checker read the release paths. The replay uses PCG64, C-order float64 arrays and no pickle. See the [plan](POOL_PROTOCOL.md) for seeds and subsets, and [the validation notes](VALIDATION.md) for scoring conventions. The last three axes of all arrays are training seed, classifier in archive order and score (log loss, 15-bin ECE, 20-bin ECE).

- `higgs_select.npy` and `airlines_select.npy` have shape (5000, 3, 7, 3), with one calibration subset per permutation.
- `airlines_eval.npy` and the existing [nested_scores.npy](results/validation/nested_scores.npy) for HIGGS have shape (2, 5000, 2, 3, 7, 3). The first three axes are sample size (250,000 then 200,000), permutation and test half.
- The companion .sha256 files are hashes of successive batches of 50 uint8 row assignment masks, one selection hash or two evaluation hashes (large then small) per batch. The analysis archive's SHA256SUMS.txt lists the file hashes separately.

The CPU replay verified all 84 original score triples and checked 1,050 triples by direct slicing for permutations 1, 2, 2500, 4999 and 5000 across both tasks. The maximum absolute discrepancy for the latter was below 1.4 × 10⁻¹⁵. A [second program](tools/check_pools.py) independently sorts and scans the candidate lists and recalculates the paired summaries and Monte Carlo errors from the score arrays. Small floating-point differences can arise on other platforms.
