import numpy as np

from model_from_scratch import (
    roc_curve_manual,
    roc_auc_score_manual,
    threshold_analysis,
)

y_true = np.array([0, 0, 1, 1])
y_scores = np.array([0.1, 0.4, 0.35, 0.9])

fpr, tpr, thresholds = roc_curve_manual(y_true, y_scores)

auc = roc_auc_score_manual(y_true, y_scores)

print("Thresholds:", thresholds)
print("FPR:", fpr)
print("TPR:", tpr)
print("ROC-AUC:", auc)

print("\nThreshold analysis:")
results = threshold_analysis(y_true, y_scores, thresholds=np.array([0.3, 0.5, 0.7]))

for row in results:
    print(row)