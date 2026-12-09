import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))

def load(split):
    return np.load(os.path.join(HERE, f"raw_{split}.npz"))["X"]


X_tr, X_va, X_te = load("training"), load("validation"), load("testing")
rng = np.random.default_rng(0)
n = len(X_te)                      # use equal sizes so the comparison is fair


def pick(X, k):
    return X[rng.choice(len(X), k, replace=False)]


def origin_auc(A, B, name):
    """Can a classifier tell which split a clip came from? 0.5 = no, 1.0 = easily."""
    X = np.vstack([A, B])
    y = np.r_[np.zeros(len(A)), np.ones(len(B))]
    clf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    p = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    print(f"{name:<32} origin AUC = {roc_auc_score(y, p):.3f}")


idx = rng.permutation(len(X_tr))[:2 * n]
origin_auc(X_tr[idx[:n]], X_tr[idx[n:]], "training vs training (control)")
origin_auc(pick(X_tr, n), pick(X_va, n), "training vs validation")
origin_auc(pick(X_tr, n), X_te, "training vs testing")
origin_auc(pick(X_va, n), X_te, "validation vs testing")