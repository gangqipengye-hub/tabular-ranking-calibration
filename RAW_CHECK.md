# Check using the original partitions

Added 21 December 2026 after the results of the two designs in HOLDOUT_PROTOCOL.md were available. This separate diagnostic was specified before examining the choices on the original calibration partition. The full test scores and the illustrative cutoff were already known.

Use all 250,000 rows of the original calibration partition to choose among the seven **raw** classifiers. Their weights and checkpoints were fixed on the training and stopping partitions. Obtain raw probabilities by applying the sigmoid to the archived calibration logits. Check the transformation against the stored raw probabilities on the original test rows. Exclude every calibrated version because its map used the calibration outcomes.

At 0.004 apply the same three-fit mean, selection rules, rounding and 15- and 20-bin conventions as for the half-splits. Lock the choices and assess them on the entire original 500,000-row test partition. Report the chosen and loss-only classifiers, their scores on each side and whether each passes on the evaluation side. If no constrained choice is available, report none. Use all four task-by-grid combinations once. Do not sample, fit, adjust the limit or attach a success rate to one decision. No pooling with the repeated splits. The original partitions predate this check, but this is still post hoc internal validation.
