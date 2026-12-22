# Evaluating the same choices at two sample sizes

These analyses extend [the original post hoc internal validation](HOLDOUT_PROTOCOL.md). They use the same previously inspected test rows, trained models and calibration maps. The protocol here describes what was run. It was written after the original results were known. First we varied the starting partition of the fixed pools. We then compared two equal-sided sample sizes and crossed selection and evaluation sizes in a further exploratory analysis. There was no prospective registration, new training or additional data.

For the extension to both tasks, 41 limits and selection from the original calibration partition, see [the plan](POOL_PROTOCOL.md) and [the paired results and reproduction steps](POOL_RESULTS.md).

## Estimand and comparison

At a mean positive-class ECE limit of 0.004, C chooses the lowest-loss candidate among eligible outputs. L minimizes natural-log loss in the same set without the limit. The candidate list breaks exact ties. Scores are computed separately for seeds 42, 102 and 202, averaged and rounded to 12 decimal places for comparison. In the individual-fit check, the same single fit is used on both sides. Predictions are never averaged. A candidate includes an output map as well as a classifier.

One directional comparison uses rows S to lock both choices and disjoint rows V to score them. All candidates share row assignments. No fallback is used when C has no eligible candidate. Outcomes use the same matched denominator for C and L. Gains count C passes with L failures. Losses of passes count the reverse. Extra loss is the mean C minus L evaluation loss over matched comparisons, including unchanged choices. Each pass is a property of an evaluation sample, not a correct prediction for one row.

## Rebuild the reported values

Work from the repository root in a copy of the tag or the analysis ZIP. These commands need NumPy. Regenerating Figure 3 also needs Matplotlib. The tested versions are Python 3.13.9, NumPy 2.3.5 and Matplotlib 3.11.2. Keep assertions enabled.

```sh
python -B tools/validation.py
python -B tools/check_validation.py
python -B tools/make_tables.py
python -B figures/holdout.py
python -B figures/size.py
```

The [independent checker](tools/check_validation.py) uses sorted choices and direct sums. It reads score arrays and all nine generated CSVs without importing the table generator. It verifies paired denominators, policy contrasts and their Monte Carlo standard errors. The [ranking supplement](paper/rankings.pdf) is optional. To recompile it after recreating the tables and [supplementary plot](figures/supplement_rankings.pdf), run `python -B figures/selection.py` from the release root and run `pdflatex -halt-on-error rankings.tex` twice inside `paper`.

## Regenerate from predictions

This step needs g++ with C++17 and the intact [row archive](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/download/v1.2.0/row_outputs.zip). Pass the archive path explicitly. Use [the release hashes](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/download/v1.8.0/SHA256SUMS.txt) to check the ZIPs.

```sh
python -B tools/check_holdout.py ../row_outputs.zip
python -B tools/replay_validation.py ../row_outputs.zip --workers 4
python -B tools/validation.py
python -B tools/check_validation.py
```

To preserve the bundled arrays while replaying, use `--out` with a separate directory and compare the resulting four files with [results/validation](results/validation) before summarizing. The summary command reads the files in the release tree. The optional `--design nested` and `--design outer` switches limit the replay to one design. Original score files under [results/holdout](results/holdout) are also required. To recreate those files, follow the [original protocol](HOLDOUT_PROTOCOL.md) and the [README](README.md).

Replay checks the ZIP and member hashes, row order and labels. The C++ scorer accumulates loss and signed errors in fixed-width bins. At internal bin edges the right bin includes the cut. A separate direct slice calculation checks all 21 raw fit vectors on both sides for three nested batches at both sizes (252 metric triples), and five parent partitions at full and subset sizes (420 triples). The first 50 pairs from the first fixed parent must agree with the original archive. All array axes below are in storage order, with NumPy float64 and pickle disabled. The three scores are log loss, 15-bin ECE and 20-bin ECE.

## Nested sample sizes on HIGGS

Use PCG64 with seed 191203. Each of 5,000 permutations of the 500,000 test positions defines two 250,000-row halves. The first 200,000 positions within each half supply its smaller subset. Retain permutation order for sampling. A comparison never puts any row on both sides. In a given direction the same choices from S are evaluated on both versions of the opposite half. The reverse direction swaps the halves of the same permutation.

- `nested_scores.npy` has shape 2 × 5,000 × 2 × 3 × 7 × 3. The axes are rows per side (250,000 then 200,000), permutation, side, seed, raw classifier and metric. The first seven entries in [design.json](results/holdout/design.json) set the raw classifier order.
- `nested_masks.sha256` stores a digest for each group of 50 permutations, full assignments then smaller assignments. Hash the C-contiguous uint8 matrix of 50 × 500,000 positions, with codes 0 for A, 1 for B and 2 for unused.
- [size_cells.csv](results/validation/size_cells.csv) reports all four size combinations, each direction and both directions together. The field `eligible=own` keeps every direction where selection at that size is possible. The figure uses `eligible=common`, the intersection across both sizes of S at the indicated bin count. ECE on V never determines eligibility. The common counts are 9,997 at 15 bins and 9,919 at 20 out of 10,000 directional attempts.
- [size_contrasts.csv](results/validation/size_contrasts.csv) pairs new minus old sizes on the common set. Differences are calculated before display rounding. With S fixed at 250,000 and V reduced to 200,000, the 15-bin change in the pass-rate difference is +2.48 percentage points (MCSE 0.19). Both absolute rates fall. In the 20-bin 250,000-by-250,000 cell the gain is +0.60 points on the common set and +0.65 on the 9,997 directions eligible at that selection size alone.

## Initial partitions for fixed roles on HIGGS

Use the first 200 permutations in the original HIGGS sequence, PCG64 seed 191202. Sort each 250,000-row half by test position. For zero-based parent j, use two independent PCG64 streams with seeds 191212 + 10000j and 191222 + 10000j. In each pool independently permute its positions 50 times, taking the first 200,000 without replacement each time. Pair the subsets by draw index. Roles remain fixed within a parent and direction. Report each direction separately. The same observations can reappear in different parents.

- `outer_scores.npy` has shape 200 × 50 × 2 × 3 × 7 × 3. The first axes are parent and subset pair. `outer_masks.sha256` gives the 50-mask matrix digest for each parent with the same byte convention as above.
- [parents.csv](results/validation/parents.csv) gives individual counts and summed loss differences by parent, bin count and direction. Parent IDs in the file start at one. [parent_summary.csv](results/validation/parent_summary.csv) includes both the full series and a check omitting the first parent. A negative parent sign reflects at most 50 internal comparisons. It does not estimate the chance of harm in deployment.

## Candidate sets, fits and uncertainty

- [policies.csv](results/validation/policies.csv) uses the original 1,000 random half-splits for both tasks. Forward is the original direction. Reverse swaps the two halves. The fit is a seed or the three-score mean. Pools are raw, seven temperature-scaled outputs alone, raw plus temperature-scaled TabularResNet, all 21 except that output, and all 21. Single-fit analyses use raw and all 21. The target output was identified after seeing its strong loss performance.
- [substitutions.csv](results/validation/substitutions.csv) breaks forward comparisons down by the selected pair. [agreement.csv](results/validation/agreement.csv) counts matches with the full set by exact model and map. The raw-only 20-bin analysis at seed 102 replaced TabularResNet with TabularMLP 223 times. The two choices passed 171 and 25 times respectively on those same evaluation halves.
- [grid_choices.csv](results/validation/grid_choices.csv) scores both selection grids against each common evaluation grid. [seed_effects.csv](results/validation/seed_effects.csv) averages three paired differences within a split when all three choices exist. This differs from selecting on mean scores.
- Positive `delta_pp` means C passed more often. Positive `delta_loss` means C incurred more log loss. To estimate a ratio of totals, let n be the number of valid comparisons and d the summed difference in each randomization unit. With J units, the estimate is sum(d) / sum(n). Its linearized MCSE is the sample standard deviation of d minus the estimate times n, divided by sqrt(J) times mean(n). In the nested analysis J is 5,000 even for both directions together. For 200 starting partitions, J is 200 per direction. At the original split level J is 1,000. Monte Carlo errors refer to the randomization under the stored data and fits. They give no population or deployment guarantee.

Use of the same test pool after selecting the threshold makes all comparisons post hoc. The extra permutations do not provide additional training runs or external test cases. Prior calibration refits in the release address a separate question. No models or calibration maps are refitted in these checks.
