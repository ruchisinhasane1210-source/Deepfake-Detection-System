import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, recall_score

tr, va, te = [np.load(f"emb_{s}.npz") for s in ["training", "validation", "testing"]]
LAYERS = [4, 6, 8, 12]

def eer(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return (fpr[i] + 1 - tpr[i]) / 2

for k, layer in enumerate(LAYERS):
    sl = slice(k * 768, (k + 1) * 768)
    sc = StandardScaler().fit(tr["X"][:, sl])
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(tr["X"][:, sl]), tr["y"])
    for name, d in [("val", va), ("test", te)]:
        p = clf.predict_proba(sc.transform(d["X"][:, sl]))[:, 1]
        pred = (p > 0.5).astype(int)
        print(f"layer {layer:2d} {name:4s} acc={accuracy_score(d['y'], pred):.4f} "
              f"AUC={roc_auc_score(d['y'], p):.4f} EER={eer(d['y'], p)*100:.2f}% "
              f"fake_recall={recall_score(d['y'], pred, pos_label=1):.2f} "
              f"real_recall={recall_score(d['y'], pred, pos_label=0):.2f}")