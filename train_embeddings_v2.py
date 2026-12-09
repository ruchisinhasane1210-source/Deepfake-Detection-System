import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, roc_curve, recall_score

tr, va, te = [np.load(f"emb_{s}.npz") for s in ["training", "validation", "testing"]]
LAYERS, DIM = [4, 6, 8, 12], 768

def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return (fpr[i] + 1 - tpr[i]) / 2

feature_sets = {f"layer{l}": slice(k * DIM, (k + 1) * DIM) for k, l in enumerate(LAYERS)}
feature_sets["all_layers"] = slice(0, DIM * len(LAYERS))

models = {
    "LogReg C=0.1": lambda: LogisticRegression(C=0.1, max_iter=3000),
    "LogReg C=1":   lambda: LogisticRegression(C=1.0, max_iter=3000),
    "SVM rbf":      lambda: SVC(kernel="rbf", C=1.0),
}

print(f"{'features':11s} {'model':13s} | val AUC | test AUC  test EER  fake_rec real_rec")
for fname, sl in feature_sets.items():
    sc = StandardScaler().fit(tr["X"][:, sl])
    Xtr, Xva, Xte = [sc.transform(d["X"][:, sl]) for d in (tr, va, te)]
    for mname, make in models.items():
        clf = make().fit(Xtr, tr["y"])
        sv, st = clf.decision_function(Xva), clf.decision_function(Xte)
        pred = (st > 0).astype(int)
        print(f"{fname:11s} {mname:13s} | {roc_auc_score(va['y'], sv):.4f}  | "
              f"{roc_auc_score(te['y'], st):.4f}    {eer(te['y'], st)*100:5.2f}%    "
              f"{recall_score(te['y'], pred, pos_label=1):.2f}     "
              f"{recall_score(te['y'], pred, pos_label=0):.2f}")