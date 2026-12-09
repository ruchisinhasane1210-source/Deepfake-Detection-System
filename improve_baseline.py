import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, recall_score

HERE = os.path.dirname(os.path.abspath(__file__))


def load(split):
    d = np.load(os.path.join(HERE, f"raw_{split}.npz"))
    return d["X"], d["y"]


X_tr, y_tr = load("training")
X_va, y_va = load("validation")
X_te, y_te = load("testing")          # labels: 0 = real, 1 = fake


def eer(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return (fpr[i] + fnr[i]) / 2


def evaluate(name, X_fit, y_fit):
    m = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    m.fit(X_fit, y_fit)
    p = m.predict_proba(X_te)[:, 1]            # probability that the clip is fake
    pred = (p >= 0.5).astype(int)
    print(f"{name:<24} acc {accuracy_score(y_te, pred) * 100:5.2f}% | "
          f"AUC {roc_auc_score(y_te, p):.3f} | EER {eer(y_te, p) * 100:5.2f}% | "
          f"fake recall {recall_score(y_te, pred, pos_label=1):.2f} | "
          f"real recall {recall_score(y_te, pred, pos_label=0):.2f}")
    return p


evaluate("Train only (as before)", X_tr, y_tr)
p = evaluate("Train + validation",
             np.vstack([X_tr, X_va]), np.concatenate([y_tr, y_va]))

plt.figure(figsize=(7, 4))
plt.hist(p[y_te == 0], bins=20, alpha=0.6, label="real clips")
plt.hist(p[y_te == 1], bins=20, alpha=0.6, label="fake clips")
plt.axvline(0.5, color="red", linestyle="--", label="0.5 cut-off")
plt.xlabel("Predicted fake probability")
plt.ylabel("Number of test clips")
plt.title("Test-set score distribution")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(HERE, "score_distribution.png"), dpi=150)
plt.show()