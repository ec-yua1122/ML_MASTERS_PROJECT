# Notebook review notes

These notebook inconsistencies are kept separate from the report so they are not silently hidden. The report uses the direct code-output counts where possible and labels recalculated metrics.

1. **Conflicting test metrics at threshold 0.1134.** Notebook cell 378's saved code output gives TN = 6,689, FP = 1,296, FN = 370 and TP = 688 (n = 9,043). Recalculation from these counts gives accuracy 81.58%, precision 34.68%, recall 65.03%, F1 45.23% and balanced accuracy 74.41%. The static summary in cell 345 instead states 82.14% accuracy and 74.10% balanced accuracy. The narrative in cell 379 reports TN = 6,678, FP = 1,301 and FN = 376, and cell 348 repeats 1,301 false positives; those values do not match the code-output counts. Rerun the evaluation cells from a clean session and update all static text and figures from one consistent set of predictions before submission.

2. **Fairness figures in the existing report are stale.** The notebook's saved subgroup-audit output (cell 359) gives a 76.56% selection rate and 3.49 selection ratio for customers aged 60+, not the 68.2% and 4.99 in the existing report. It also reports 34.30% for single customers. The refined report follows the cell 359 output and labels the selection ratio relative to the overall 21.94% selection rate.

3. **OOF threshold-selection caveat.** Threshold probabilities are out-of-fold with respect to each fold's model fit, but the hyperparameters were selected using the same five folds. The OOF threshold scores are therefore not fully independent of model selection. The untouched test set still provides the final predictive evaluation; nested cross-validation or a dedicated calibration split would better isolate threshold selection in future work.

4. **Dataset availability.** The repository contains the notebook and PDFs but not `bank-full.csv`. A clean run requires the assignment-supplied dataset to be placed where the notebook's loader expects it, set through `BANK_CSV_PATH`, or available in the configured Colab Drive location.
