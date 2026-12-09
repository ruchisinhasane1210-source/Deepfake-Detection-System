import numpy as np, joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay)

# ---------------- settings ----------------
THRESH = 0.50                       # clip-level decision threshold
RAISE_T, NEED_RAISE = 0.50, 2       # call-level rule: alert if 2 chunks in a row are >= RAISE_T
CALL_LEN = 28                       # chunks per simulated call (about 56 s)
N_CALLS = 1000                      # simulated calls per class
N_BOOT = 1000                       # resamples for the confidence intervals
SEED = 0
# ------------------------------------------

bundle = joblib.load("w2v_model.joblib")
sc, clf = bundle["scaler"], bundle["clf"]
te = np.load("emb_testing.npz")
y = te["y"]                         # 0 = real, 1 = fake
p = clf.predict_proba(sc.transform(te["X"]))[:, 1]
pred = (p >= THRESH).astype(int)

def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return (fpr[i] + 1 - tpr[i]) / 2

# ---------- 1) clip-level metrics ----------
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
print(f"TEST SET: {len(y)} clips ({int((y == 0).sum())} real, {int((y == 1).sum())} fake)\n")
print("CLIP-LEVEL RESULTS (threshold %.2f)" % THRESH)
print(f"  accuracy          : {accuracy_score(y, pred) * 100:6.2f}%")
print(f"  AUC               : {roc_auc_score(y, p):6.4f}")
print(f"  EER               : {eer(y, p) * 100:6.2f}%")
print(f"  fake recall       : {recall_score(y, pred, pos_label=1) * 100:6.2f}%   (fake clips caught)")
print(f"  real recall       : {recall_score(y, pred, pos_label=0) * 100:6.2f}%   (real clips correctly passed)")
print(f"  fake precision    : {precision_score(y, pred, pos_label=1) * 100:6.2f}%   (alerts that were truly fake)")
print(f"  fake F1           : {f1_score(y, pred, pos_label=1) * 100:6.2f}%")
print(f"  false alarm rate  : {fp / (fp + tn) * 100:6.2f}%   (real clips wrongly flagged)")
print(f"  miss rate         : {fn / (fn + tp) * 100:6.2f}%   (fake clips missed)")
print(f"  confusion matrix  : real->real {tn}, real->fake {fp}, fake->real {fn}, fake->fake {tp}")

# ---------- 2) 95% confidence intervals (bootstrap) ----------
rng = np.random.default_rng(SEED)
accs, aucs, eers = [], [], []
for _ in range(N_BOOT):
    idx = rng.integers(0, len(y), len(y))
    if len(np.unique(y[idx])) < 2:
        continue
    accs.append(accuracy_score(y[idx], pred[idx]))
    aucs.append(roc_auc_score(y[idx], p[idx]))
    eers.append(eer(y[idx], p[idx]))
def ci(v, scale=1.0):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return f"{lo * scale:.2f} - {hi * scale:.2f}"
print("\n95% CONFIDENCE INTERVALS (bootstrap, %d resamples)" % N_BOOT)
print(f"  accuracy : {ci(accs, 100)} %")
print(f"  AUC      : {ci(aucs)}")
print(f"  EER      : {ci(eers, 100)} %")

# ---------- 3) call-level accuracy with the alert rule ----------
def call_flagged(probs):
    hits = probs >= RAISE_T
    return bool(np.any(hits[:-1] & hits[1:])) if NEED_RAISE == 2 else bool(np.any(hits))

pools = {"real": p[y == 0], "fake": p[y == 1]}
rates, frac = {}, {}
for cls, pool in pools.items():
    flagged, pct = 0, []
    for _ in range(N_CALLS):
        call = rng.choice(pool, CALL_LEN, replace=False)
        flagged += call_flagged(call)
        pct.append((call >= RAISE_T).mean())
    rates[cls] = flagged / N_CALLS
    frac[cls] = float(np.mean(pct))
call_acc = ((1 - rates["real"]) + rates["fake"]) / 2
print(f"\nCALL-LEVEL RESULTS ({N_CALLS} simulated calls per class, {CALL_LEN} chunks each)")
print(f"  fully REAL calls judged REAL : {(1 - rates['real']) * 100:6.2f}%   "
      f"(false alarm on a real call: {rates['real'] * 100:.2f}%)")
print(f"  fully FAKE calls judged FAKE : {rates['fake'] * 100:6.2f}%   "
      f"(missed fake call: {(1 - rates['fake']) * 100:.2f}%)")
print(f"  overall call-level accuracy  : {call_acc * 100:6.2f}%")
print(f"  average chunks flagged       : real calls {frac['real'] * 100:.1f}%, fake calls {frac['fake'] * 100:.1f}%")

# ---------- 4) comparison with the earlier baseline ----------
print("\nCOMPARISON ON THE SAME TEST SPLIT")
print("  model                                  accuracy    AUC     EER")
print("  Random Forest on MFCC (baseline)         71.57%   0.8360  26.84%")
print("  CNN on mel-spectrograms                  62.99%   0.8150  26.84%")
print(f"  wav2vec2 + augmentation (final)        {accuracy_score(y, pred) * 100:7.2f}%   "
      f"{roc_auc_score(y, p):.4f}  {eer(y, p) * 100:5.2f}%")

# ---------- plots ----------
ConfusionMatrixDisplay(confusion_matrix(y, pred), display_labels=["real", "fake"]).plot(cmap="Blues")
plt.title("Final model - test confusion matrix"); plt.tight_layout()
plt.savefig("final_confusion_matrix.png", dpi=150); plt.close()

fpr, tpr, _ = roc_curve(y, p)
plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, label=f"final model (AUC {roc_auc_score(y, p):.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=0.8)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("Final model - test ROC"); plt.legend(); plt.tight_layout()
plt.savefig("final_roc.png", dpi=150); plt.close()
print("\nsaved final_confusion_matrix.png and final_roc.png")