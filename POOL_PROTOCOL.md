# Selection from the original calibration partition and a paired evaluation-size check

This is the plan for a retrospective extension of the v1.7.0 analysis. The previous HIGGS size comparison, original calibration and test scores, and other earlier analyses were already known. This file is a reproducibility record. There was no prospective registration or new test sample.

## Data, rules and units

Use the v1.2.0 row archive. Verify the archive, relevant input files, label order and original partition membership. Restrict selection to the seven raw predictors. No map fitted on the calibration rows may be a candidate. On the original calibration partition reconstruct probabilities with the logistic function applied to stored logits as in raw_partition.py. On the original test partition use the stored raw probabilities. No retraining or fitting. The same rows are shared by the three fits and all candidates in a comparison. Follow VALIDATION.md for loss, positive-class ECE, bin-edge convention, order of candidates, 12-decimal rounding after averaging scores and ties.

Keep the previously examined 41 limits from 0.00380 through 0.00420 in steps of 0.00001. The focal value is 0.004. Run both 15- and 20-bin evaluations on both tasks. The constrained rule C chooses the lowest selection loss among candidates meeting the limit. L minimizes selection loss in the same list regardless of ECE. No fallback is inserted when C has no choice. Use directional comparisons, averaging scores over training seeds before selection and on evaluation. Report both absolute pass rates on identical matched comparisons, counts, mean paired evaluation loss difference and C minus L in percentage points. In each contrast keep the same choices when changing the evaluation sample. Count meaningful zero differences and all attempted and excluded comparisons. Keep pairs from a permutation together as one unit in the ratio MCSE calculation in VALIDATION.md.

## Sampling

For each task, use 5,000 permutations of the original 500,000 test positions. Reuse the HIGGS assignments and scores in results/validation/nested_scores.npy (PCG64 seed 191203). For Airlines use the same construction with PCG64 seed 191204. The first and second halves supply two evaluation sets of 250,000 rows. Each also supplies a nested evaluation set from the first 200,000 rows of that half. Samples use the stored row order and no replacement within a permutation.

Independently of test permutations, choose 200,000 rows without replacement from the disjoint original 250,000-row calibration partition. Make 5,000 successive permutations of those positions and take each prefix of length 200,000. Use PCG64 seeds 211211 for HIGGS and 211212 for Airlines. Pair calibration subset i with test permutation i. Apply its single pair of choices to both evaluation halves and their nested subsets. Thus the two evaluations share selections. Do not treat 10,000 directions as independent. Also show the non-random selection using all 250,000 original calibration rows.

For comparison use the opposite test half as S (250,000 or first 200,000 rows) as in the earlier design. Give results with each design's own feasible denominator and on the intersection of eligible directions for both test-based sizes of S. At S of 200,000 rows compare selection sources using exactly the same V on the joint feasible set for those sources. The source change also changes sampling fractions and the available pools. It cannot single out a causal effect of complementarity.

## Diagnostics and reporting

For the original HIGGS contrasts at 0.004, tabulate the paired transitions in passing at the two sizes and break down net changes by candidate substitution, retaining unchanged choices. For all four sample-size combinations inspect the original 41 limits. Describe sign changes between evaluation sizes without treating the limits as independent trials or optimizing a threshold. Keep null, adverse and infeasible outcomes. Report Monte Carlo precision conditional on these fitted models and pools. No estimate certifies a risk level or deployment performance.
