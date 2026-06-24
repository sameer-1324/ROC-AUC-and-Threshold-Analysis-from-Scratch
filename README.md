## ROC-AUC and Threshold Analysis from Scratch

This project implements ROC curve, ROC-AUC, and threshold analysis using NumPy only.

Many classification models output probabilities or scores instead of final labels.

Example:

score >= threshold → predict 1
score < threshold  → predict 0

Changing the threshold changes the confusion matrix values:

- TP: true positives
- TN: true negatives
- FP: false positives
- FN: false negatives

### Threshold Analysis

Threshold analysis calculates metrics such as accuracy, precision, recall, F1, TPR, and FPR at different thresholds.

This helps choose a threshold based on business needs.

For example:

- fraud detection may prefer higher recall
- spam filtering may prefer higher precision

### ROC Curve

ROC curve plots:

- x-axis: False Positive Rate
- y-axis: True Positive Rate

TPR = TP / (TP + FN)

FPR = FP / (FP + TN)

The curve shows how TPR and FPR change as the threshold changes.

### ROC-AUC

AUC means Area Under the Curve.

ROC-AUC summarizes the ROC curve into one number.

Interpretation:

- AUC = 1.0 means perfect ranking
- AUC = 0.5 means random guessing
- AUC < 0.5 means worse than random

ROC-AUC measures how well the model ranks positive examples above negative examples.