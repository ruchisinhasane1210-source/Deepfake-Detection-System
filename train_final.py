import numpy as np, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

tr, va = np.load("emb_training.npz"), np.load("emb_validation.npz")
ar, af = np.load("emb_aug_real.npz"), np.load("emb_aug_fake.npz")

X = np.vstack([tr["X"], va["X"], ar["X"], af["X"]])
y = np.concatenate([tr["y"], va["y"], ar["y"], af["y"]])
print("training on", X.shape, "| real:", int((y == 0).sum()), "fake:", int((y == 1).sum()))

sc = StandardScaler().fit(X)
clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(X), y)
joblib.dump({"scaler": sc, "clf": clf}, "w2v_model.joblib")
print("saved w2v_model.joblib")