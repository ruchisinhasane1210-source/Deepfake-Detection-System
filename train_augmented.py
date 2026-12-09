import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, roc_curve, recall_score

RUN_SVM = False      # set True only if you are happy to wait a long time
DIM = 768

tr, va, te = [np.load(f"emb_{s}.npz") for s in ["training", "validation", "testing"]]
ar, af = np.load("emb_aug_real.npz"), np.load("emb_aug_fake.npz")

X_orig, y_orig = tr["X"], tr["y"]
X_aug = np.vstack([ar["X"], af["X"]])
y_aug = np.concatenate([ar["y"], af["y"]])
X_both = np.vstack([X_orig, X_aug])
y_both = np.concatenate([y_orig, y_aug])
print(f"original train {X_orig.shape}, augmented {X_aug.shape}, combined {X_both.shape}\n")

def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return (fpr[i] + 1 - tpr[i]) / 2

feature_sets = {"layer4": slice(0, DIM), "all_layers": slice(0, 4 * DIM)}
train_sets = {"original only": (X_orig, y_orig), "original + augmented": (X_both, y_both)}

models = {"LogReg C=0.1": lambda: LogisticRegression(C=0.1, max_iter=3000)}
if RUN_SVM:
    models["SVM rbf"] = lambda: SVC(kernel="rbf", C=1.0)

print(f"{'train data':22s} {'features':11s} {'model':13s} | val AUC | test AUC  test EER  fake_rec real_rec")
for tname, (Xt, yt) in train_sets.items():
    for fname, sl in feature_sets.items():
        sc = StandardScaler().fit(Xt[:, sl])
        Xtr = sc.transform(Xt[:, sl])
        Xva, Xte = sc.transform(va["X"][:, sl]), sc.transform(te["X"][:, sl])
        for mname, make in models.items():
            clf = make().fit(Xtr, yt)
            sv, st = clf.decision_function(Xva), clf.decision_function(Xte)
            pred = (st > 0).astype(int)
            print(f"{tname:22s} {fname:11s} {mname:13s} | {roc_auc_score(va['y'], sv):.4f}  | "
                  f"{roc_auc_score(te['y'], st):.4f}    {eer(te['y'], st)*100:5.2f}%    "
                  f"{recall_score(te['y'], pred, pos_label=1):.2f}     "
                  f"{recall_score(te['y'], pred, pos_label=0):.2f}")