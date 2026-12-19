# When Log Loss and Calibration Error Disagree on Tabular Classifiers

[Release v1.0.0](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/tag/v1.0.0) · [Training code](evidence/BINARY_V1/source) · [Test scores](evidence/BINARY_V1/scores.csv) · [Frontier analysis](tools/frontier.py) · [Results by task](results/frontier/stable_leaders.csv)

We compare seven classifiers on Airlines and HIGGS across three training seeds. Each task has 1,000 shared test resamples. We examine log loss and expected calibration error (ECE) in 15 equal-width bins before calibration, after temperature scaling and after isotonic regression.

On uncalibrated HIGGS, both original leaders stayed first at all three seeds in 599 of the 1,000 resamples. In 349 of those 599, a classifier entered or left the Pareto frontier at one or more seeds. In 266 of the 349, the change affected only one seed. These counts describe the recorded fits and splits. See the [seed and margin breakdown](results/frontier/margins.csv), [individual draws](results/frontier/higgs_draws.csv) and [calibration refit comparisons](results/frontier/same_winner.csv).

## Choose a reproduction path

| Goal | Files |
| --- | --- |
| Check published scores and redraw figures | Clone the repository at tag `v1.0.0` or download [reproducibility.zip](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/download/v1.0.0/reproducibility.zip). The 126 score arrays, computation scripts and reference results are included. |
| Repeat the resampling from model outputs | Also obtain [row_outputs.zip](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/download/v1.0.0/row_outputs.zip) (1.58 GB). The [row-level guide](ROW_OUTPUTS.md) describes 80 original NPZ files with split identifiers, labels, logits, probabilities and fold outputs. No original feature tables or trained weights are distributed. |
| Inspect the original training | Start with [recorded training source](evidence/BINARY_V1/source), [protocol](evidence/BINARY_V1/protocol.json), [versions](evidence/BINARY_V1/versions.json) and the [runner archive](evidence/A100_source.zip). The five-fold tree ensemble serves as a separate control. Training is not needed to reproduce the score analysis. |

Download [SHA256SUMS.txt](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/download/v1.0.0/SHA256SUMS.txt) from the release to check the two ZIP files. Each archive also includes its own manifest of extracted files. Verify checksums before running scripts in a working copy. The scripts overwrite derived outputs.

The Airlines source is [OpenML 42728](https://www.openml.org/d/42728) (CC0, US Bureau of Transportation Statistics records). The [UCI HIGGS dataset](https://doi.org/10.24432/C5V312) by P. Baldi, P. Sadowski and D. Whiteson is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We used the [pinned Parquet snapshot](https://huggingface.co/datasets/jxie/higgs/tree/d53733cf80e5059f189f38c1b542d581377629a0), partitioned the data and derived row identifiers and model predictions. See [source notes and transformations](ROW_OUTPUTS.md) for details. These terms apply to the respective source data.

The analysis below uses the archive root as its working directory. The original experiment records are in `evidence/BINARY_V1`. The `results` directory contains derived statistics and score arrays. Evaluation runs on CPU.

## Rebuild the article tables, plots and numerical diagnostics

Run these commands from the archive root in the same Python environment as the first analysis. See evidence/cpu_versions.json. Python 3.13, NumPy 2.3.5, SciPy 1.16.3, scikit-learn 1.9.1 and Matplotlib 3.11.2 were used for the analysis and figures. Use Python without the -O flag because these checks rely on assertions.

```sh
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
python -B tools/make_tables.py
python -B figures/primary.py
python -B figures/contrasts.py
python -B figures/selection.py
```

The independent check recomputes paired counts from 126 score arrays and writes its audit to qa/independent_joint.json. It also compares the accelerated scores with 46 reference calculations. A check of equal counts with different memberships uses the number in the same column of joint_contrasts.csv minus the number of unchanged sets (1,000 minus changed_sets). Identical sets necessarily have the same size.

The audit_session report refers to the archived training summary. The later bootstrap files are separate. The original 1,000 paired draws per training seed are in evidence/BINARY_V1/TASK/SEED/rank_draws.npz. Test multiplicities in that analysis were shared across models and maps within a training seed. Its seed-specific draws must not be aligned across training seeds. The set-level overlap, within-seed directional retention, counting arguments and constant controls are rebuilt by audit_review.py. The constants in the two post-hoc comparisons are the analytic full-calibration optima for these two tasks.

For exact score reproduction on the supplied draws the results directory is sufficient. To verify the original NPZ files, download row_outputs.zip from the same release, verify it with `python -B tools/package_rows.py --verify row_outputs.zip`, and extract it alongside this package. See ROW_OUTPUTS.md. The commands below assume original_npz/airlines and original_npz/higgs. Neither these files nor the binaries compiled locally are present in the lightweight analysis ZIP.

## Follow the pairwise choices and the effect of refitting

The first command sequence regenerates ten tables in results/selection and the new Figure 3. The earlier plot of leader frequencies is available in figures/supplement_leaders.pdf. The seven candidates in array order are XGBoost, LightGBM, CatBoost, TabularMLP, TabularResNet, PLRResNet and GPR-Net. Comparisons use scores rounded to 12 decimals.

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

Start from another fresh extraction and move the two task folders under results to a separate reference directory, leaving the rest of results intact. This is essential for a fresh computation because the score scripts resume completed model files. The sampler writes approximately 1.5 GB of temporary arrays under qa/weights. Use a C++17 compiler available as g++ (validated with GCC 15.1.0, MinGW-w64 x86-64 on Windows). Run scripts from the root in this order.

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
3. The refit code uses integer multiplicities, solves the bounded convex loss in inverse temperature using safeguarded Newton steps, and fits weighted isotonic regression with pooled adjacent violators. It treats equal inputs jointly, uses linear interpolation between adjacent blocks and clips the fitted map outside its domain. The temperature bound is the same as the original log-temperature interval. The original fit initializes the optimizer. The scoring grid and probability clipping follow the original experiment. On 46 selected model-draw combinations, the independent scorer explicitly repeats calibration rows and uses the original SciPy and scikit-learn routines. The maximum absolute differences for 10 scores and temperature appear in results/validation.json. Small solver and floating-point differences are expected.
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

Each task uses shared, disjoint training, stopping, calibration and test partitions. The 18 panels cover two tasks, three training seeds and three probability settings (raw, temperature scaling and isotonic regression). The seven ranked classifiers yield 21 pairs. The five-fold tree ensemble is a separate control. A reversal occurs when log loss and 15-bin equal-width expected calibration error (ECE) order a pair in opposite directions after rounding to 12 decimal places.

Each dataset and seed uses 1,000 ordinary paired draws of 500,000 test rows with replacement, using the random seed `9000 + training_seed`. All predictors and settings share the row multiplicities within a draw. The 95% percentile intervals are pointwise and conditional on the fitted models, calibration maps and fixed bin boundaries. They omit refitting, route or date clustering and adjustments for model selection or multiple comparisons.

- `paired_intervals.csv` gives ECE differences (A minus B). Each group contributes 69 within-setting 15-bin contrasts, six five-bin boundary contrasts and 16 calibrated-versus-raw contrasts.
- `panels.csv` fixes the observed runner-up and lowest-ECE model for each gap. Their interval includes zero in 17 of 18 panels. Each bootstrap draw ranks all seven classifiers afresh. The arrays `logloss` and `ece15` in `rank_draws.npz` have shape `(1000, 3, 8)` in draw, setting and predictor order. Read the `modes` and `models` arrays for labels.
- `overlap.csv` counts distinct reversed pairs across seeds. Raw Airlines has 13 reversals per seed and 12 pairs in common. After isotonic calibration, HIGGS has 7, 10 and 9 reversals in seed order, with no pair common to all three.

## 4. Source provenance and HIGGS correction

`A100_source.zip` preserves the initial training code. `BINARY_V1/source/` also contains the scheduler and the HIGGS cache resolver used in the session. The initial data loader transposed two filename suffixes. At the pinned revision, training shard `00002` ends in `084937299d5ac0ac.parquet` and `00003` ends in `ad8bd8bb815e7633.parquet`. The resolver verified all six original SHA-256 digests in the prescribed shard order. Use `BINARY_V1/higgs_resolution.json` for the actual filenames and digests.

`corrected_data_pipeline.py` changes only those two filenames for a separate training run. Keep the original source and protocol intact for the CPU replay. `historical_results.json` records the earlier experiments separately and supplies no input to this replay.
