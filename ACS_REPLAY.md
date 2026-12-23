# ACSIncome 2018 · CPU reproduction

The [results summary](ACS_RESULTS.md) distinguishes the single comparison from sensitivity to the choice of rows. The [local protocol](ACS_PROTOCOL.md) fixes the limit, grids, samples and candidate sets. It was written after the Airlines and HIGGS analyses and before downloading this survey. [The recorded timestamp and digest](acs/plan_lock.json) document that local sequence. There was no registration with a third party. The records below examine selection on a new task with newly trained classifiers. They do not evaluate an income model trained on the other tasks.

## Reproduce the decisions without training

From a fresh copy of the release, use Python 3.11 or later with NumPy and keep assertions enabled. Run the commands from the repository root.

```sh
python -B acs/check.py
python -B acs/summarize.py
python -B acs/feasibility.py
python -B acs/check.py
```

The first check validates the supplied results. The second command rebuilds six CSV files from aggregate scores and saved choices. The third creates the post hoc breakdown by feasibility. The last check independently sorts candidates by loss and checks the first eligible candidate, the paired denominators and the uncertainty calculations. It covers every configuration, including the 41 limits and cases with no feasible choice. The archived scores are the appropriate inputs for an exact numerical comparison with the paper. No login, internet connection, GPU, compiler or survey records are needed for these four commands.

- [Full-pool scores](results/acs/full_scores.csv) include each seed and the means. Each row is an aggregate over 350,000 people. The tree prior is a diagnostic only.
- [Full-pool decisions](results/acs/full_choices.csv) give the choice under each rule, both selection and evaluation scores and the paired log-loss interval. The primary observation is the row with `fit=mean`, `pool=raw`, `bins=20`. For the planned addition of one scaled output, use `pool=add_T`.
- [Paired subsets](results/acs/paired.csv) use `S` and `V` in thousands of people. The main repeated comparison also has `S=250`, `V=250`. These draws are conditional on the two original pools. Each subset spans at least the target number of people, with the final serial kept intact.
- [Feasibility](results/acs/feasibility.csv) partitions each set of 1,000 draws by eligibility in two nested pools. The groups are eligible in both pools, newly eligible after adding scaled TabularResNet, and eligible in neither. Counts and both losses use only that group. This breakdown was added after seeing the data. It introduces no new selection rule.
- [Choice counts](results/acs/choice_counts.csv) and [paired changes in evaluation size](results/acs/size_change.csv) use the same choices at both evaluation sizes. [Limit sensitivity](results/acs/limits.csv) uses mean scores from seven raw classifiers.
- [Training records](results/acs/training/) contain the actual stopping curves, selected epochs and rounds, model settings, digests of the fitted arrays and training code. [Calibration records](results/acs/maps.csv) cover 21 classifier fits and three tree priors.

## Interpretation

C minimizes selection log loss among candidates with selection ECE at most the limit. L minimizes loss on the same selection data without the limit. `delta_loss` and `delta_pp` use C minus L on matched evaluations. The latter is in percentage points. `changed` compares output identities including the calibration method. `changed_model` compares the underlying classifiers alone. `delta_on_changes` is the mean loss difference when the outputs differ. `none` counts attempts without a feasible C. Both paired pass fractions use `paired = attempts - none`. The `L_pass_all`, `L_pct_all` and `L_loss_all` columns include every attempt. With no matches the rate and loss contrasts are undefined and their cells are empty. Identical choices give an exact zero paired difference.

For the single fixed comparison, let the person-level difference in log loss be d and its mean be D. At each of the G distinct evaluation serials, sum (d − D) over the people in that serial to obtain u. The variance estimate is G/(G − 1) times the sum of u² divided by the squared person count. The interval uses 1.95996398454 standard errors on either side. This is a cluster-robust calculation for a fixed pair of predictors and independent serials. It omits training variation, survey weights and the broader survey design. See [Cameron and Miller (2015)](https://doi.org/10.3368/jhr.50.2.317). The covariance matrix included with the V scores is the multivariate form of this calculation. It contains no individual rows.

For the subset checks, each repetition permutes selection and evaluation serials separately. Standard errors describe Monte Carlo precision of paired averages under that sampling procedure. They are conditional on the data, fits and maps. Subset overlaps prevent interpreting the repetitions as independent datasets. Changes across the two evaluation sizes use the same selected pair and both nested subsets. The choice of limit traces back to HIGGS.

## Rebuild from public microdata

The [Census Bureau archive](https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/) supplies the 2018 one-year national person file `csv_pus.zip`. The study uses 50 states and the District of Columbia. Puerto Rico has a separate file. Apply the [ACSIncome definition of Ding et al. (2021)](https://proceedings.neurips.cc/paper/2021/hash/32e54441e6382a7fbacbbbaf3c450059-Abstract.html) to that exact national extract. The [reference implementation](https://github.com/socialfoundations/folktables/blob/main/folktables/acs.py) documents the ten fields, eligibility criteria and unadjusted income target. The retained 1,659,616 people share 1,005,002 serials. A housing unit has a shared serial and group quarters use the public-file serial. The estimand is unweighted performance in this extract. These comparisons provide no basis for decisions about people or for subgroup fairness claims.

Use [the recorded environment](results/acs/versions.json) and a C++17 compiler (g++ or clang++). The installed PyTorch build supports CUDA. Every ACS network used CPU tensors and float32. The CPU-only PyTorch wheel is sufficient. NumPy, SciPy, pandas, scikit-learn, requests, XGBoost, LightGBM, CatBoost and PyTorch are needed. For the additional checks, the recorded installation used GCC 15.1.0 (MinGW-w64), PyArrow 21.0.0 for the independent CSV reader and threadpoolctl 3.5.0 to bound matrix operations. The optional psutil 7.0.0 package lowers Windows process priority. A clean sibling folder avoids mixing new fits with the archived results. Use a private working location for that folder.

```sh
python -B acs/rerun.py ../income-replay --stage-only
python -B acs/rerun.py ../income-replay
```

The first command only stages code, the archived training recipe and input manifests. The second downloads the official file and runs the study. Supply `--input path/to/csv_pus.zip` to reuse a local copy. The input [SHA-256](results/acs/source.json) must match. The preparation stage checks the [partition digests](results/acs/split.json). No previously fitted classifiers or saved test scores enter training. The same command resumes completed jobs after interruption. Set `ACS_THREADS` to limit native CPU threads. The recorded run used five. With `--input`, the local input receipt records the file verification time. Hardware, library builds and thread counts can change the new fits.

The run produces a private working area, including person records, generated serial masks, labels, logits, calibration maps and weights, under `../income-replay/private_acs/`. Keep this folder local. Only code and aggregate results from this study are published. The older downloadable row archive covers Airlines and HIGGS only.

The classifier and fold budgets come from [the original snapshot](evidence/A100_source.zip). The neural architecture classes are unchanged. The CPU loader standardizes the three ordered features and constructs binary indicators in each batch. Trees use sparse matrices with explicit active indicators. The training vocabulary is shared across the hybrid folds. Fold fitting and internal stopping exclude held-out serials. The first standalone XGBoost model at seed 42 used [the initial writer](acs/trees_first.py). [The current writer](acs/trees.py) accommodates non-ASCII paths and logs progress. The initial LightGBM write failed and the fit was rerun with the same settings. One CatBoost fit at seed 42 restarted after an interruption. No scores from incomplete attempts entered the tables.

## Inspect the sequence and independently check the local run

[The choice receipt](results/acs/choice_lock.json) binds the S scores, calibration and training records, split and draw digests, policy code and complete choices. The scoring script validates it before using V outcomes. The initial eligibility and split step necessarily processes the income field. The saved training program only reads outcomes for training and stopping. The calibration step uses the separate calibration file. The local execution times in [the numerical audit](results/acs/audit.json) are evidence of the sequence, without independent time certification.

The score cubes have shape (2001, 3, 21, 3), indexed by sample, seed, output and metric. Sample zero is the full pool, samples 1 to 1000 are the 200k prefixes and 1001 to 2000 are their 250k supersets. The fields are natural-log loss, 15-bin ECE and 20-bin ECE. The two accompanying metadata files give the exact order of [S](results/acs/scored_S.json) and [V](results/acs/scored_V.json). Raw, temperature-scaled and isotonic outputs are grouped by method. Seeds are 42, 102 and 202. Comparisons round mean scores to 12 decimals. `choices.npz` uses zero-based candidate positions and −1 for no feasible choice.

After a full local rebuild run these commands from the new work directory. They require the private artifacts. Inspect only trusted model files.

```sh
cd ../income-replay
python -B acs/audit_design.py
python -B acs/audit_weights.py
python -B acs/audit_source.py
python -B acs/audit_scores.py --complete
```

The checks reconstruct serial assignments, reload weights to verify sampled logits, parse the original CSV files with Arrow, refit the maps, recompute sample metrics and check cluster intervals from individual paired losses. An independent inverse-temperature calculation solves the derivative equation. With `--complete`, a separate implementation builds matrices of whole-serial totals and multiplies them by nested membership matrices. It recalculates loss and both ECE grids for all 252,126 sample, training seed and candidate combinations, checks all frozen selection decisions and evaluation pass indicators, and compares the 63 by 63 loss covariance matrix. The checks use CPU only.

## Software and assistance

OpenAI Codex assisted with planning, coding, computation and verification. The experiment-design and resource-planning guides in [Kassis et al. (2026), Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065) informed workflow checks. The code above implements the study-specific analysis.
