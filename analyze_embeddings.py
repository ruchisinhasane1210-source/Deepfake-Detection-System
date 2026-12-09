import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_curve, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, recall_score, precision_score)

LAYER_INDEX = 1     # 0=layer4, 1=layer6, 2=layer8, 3=layer12  (set after we see results)
C = 0.1
DIM = 768

tr, va, te = [np.load(f"emb_{s}.npz") for s in ["training", "validation", "testing"]]
sl = slice(LAYER_INDEX * DIM, (LAYER_INDEX + 1) * DIM)

sc = StandardScaler().fit(tr["X"][:, sl])
clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(tr["X"][:, sl]), tr["y"])
p_va = clf.predict_proba(sc.transform(va["X"][:, sl]))[:, 1]
p_te = clf.predict_proba(sc.transform(te["X"][:, sl]))[:, 1]

# 1) ROC curves
plt.figure(figsize=(5, 5))
for name, d, p in [("validation", va, p_va), ("test", te, p_te)]:
    fpr, tpr, _ = roc_curve(d["y"], p)
    plt.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(d['y'], p):.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=0.8)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("ROC: wav2vec2 embeddings"); plt.legend(); plt.tight_layout()
plt.savefig("roc_embeddings.png", dpi=150); plt.close()

# 2) Score distributions on test
plt.figure(figsize=(6, 4))
plt.hist(p_te[te["y"] == 0], bins=40, alpha=0.6, label="real")
plt.hist(p_te[te["y"] == 1], bins=40, alpha=0.6, label="fake")
plt.xlabel("fake confidence"); plt.ylabel("clips"); plt.legend()
plt.title("Test score distribution"); plt.tight_layout()
plt.savefig("score_hist_test.png", dpi=150); plt.close()

# 3) Confusion matrix at 0.5
cm = confusion_matrix(te["y"], (p_te > 0.5).astype(int))
ConfusionMatrixDisplay(cm, display_labels=["real", "fake"]).plot(cmap="Blues")
plt.title("Test confusion matrix (threshold 0.5)"); plt.tight_layout()
plt.savefig("cm_embeddings_test.png", dpi=150); plt.close()

# 4) Metrics at several thresholds (analysis only)
print("threshold  fake_recall  real_recall  fake_precision")
for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
    pred = (p_te > t).astype(int)
    print(f"  {t:.1f}        {recall_score(te['y'], pred, pos_label=1):.2f}         "
          f"{recall_score(te['y'], pred, pos_label=0):.2f}         "
          f"{precision_score(te['y'], pred, zero_division=0):.2f}")