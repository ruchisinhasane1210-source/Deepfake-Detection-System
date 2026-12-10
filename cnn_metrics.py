"""CNN test metrics from the saved scores - no TensorFlow needed.

Uses cnn_test_scores.npy (saved by train_cnn.py) and the test labels in raw_testing.npz.
Run from the EDI folder:  python cnn_metrics.py
"""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

p = np.load("cnn_test_scores.npy").ravel()          # probability that a clip is fake
y = np.load("raw_testing.npz")["y"].astype(int)     # 0 = real, 1 = fake
assert len(p) == len(y), f"length mismatch: {len(p)} scores vs {len(y)} labels"

pred = (p >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()

fpr, tpr, _ = roc_curve(y, p)
fnr = 1 - tpr
eer = fpr[np.nanargmin(np.abs(fnr - fpr))]

print(f"CNN on test set ({len(y)} clips, threshold 0.50)")
print(f"  accuracy    : {(tp + tn) / len(y) * 100:.2f}%")
print(f"  AUC         : {roc_auc_score(y, p):.4f}")
print(f"  EER         : {eer * 100:.2f}%")
print(f"  fake recall : {tp / (tp + fn):.2f}")
print(f"  real recall : {tn / (tn + fp):.2f}")