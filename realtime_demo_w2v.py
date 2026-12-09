import os, sys, glob, random
import numpy as np, librosa, joblib
from w2v_utils import embed, SR

# ---------------- settings ----------------
ROOT = r"D:\Ruchi\Ruchi_Study\SY_IT-E_Ruchi\EDI\for-rerec\for-rerecorded"      # <-- paste the same ROOT line you used in extract_embeddings.py

# usage: python realtime_demo_w2v.py [RAISE_T] [CLEAR_T]
RAISE_T = float(sys.argv[1]) if len(sys.argv) > 1 else 0.50   # confidence that counts toward raising
CLEAR_T = float(sys.argv[2]) if len(sys.argv) > 2 else 0.30   # confidence below which counts toward clearing
NEED_RAISE = 2        # consecutive high chunks needed to raise the alert
NEED_CLEAR = 3        # consecutive low chunks needed to clear the alert
SEED = 1              # change to sample different clips

# call layout: (class, number of chunks)
CALL = [("real", 10), ("fake", 10), ("real", 8)]
# ------------------------------------------

bundle = joblib.load("w2v_model.joblib")
sc, clf = bundle["scaler"], bundle["clf"]

# pick clips without repeats
random.seed(SEED)
pools = {}
for cls in ("real", "fake"):
    files = glob.glob(os.path.join(ROOT, "testing", cls, "*.wav"))
    need = sum(n for c, n in CALL if c == cls)
    if len(files) < need:
        sys.exit(f"Found {len(files)} files in {os.path.join(ROOT, 'testing', cls)} "
                 f"but need {need}. Check ROOT.")
    random.shuffle(files)
    pools[cls] = files

chunks = []
for cls, n in CALL:
    chunks += [(pools[cls].pop(), cls) for _ in range(n)]

first_fake = next(i for i, (_, t) in enumerate(chunks, 1) if t == "fake")
print(f"Raise: conf >= {RAISE_T:.2f} for {NEED_RAISE} chunks | "
      f"Clear: conf < {CLEAR_T:.2f} for {NEED_CLEAR} chunks")
print(f"Fake audio begins at chunk {first_fake}\n")

alert = False
hi = lo = 0
raised_at, cleared_at = [], []
false_alert_chunks = 0

for i, (f, truth) in enumerate(chunks, 1):
    wav, _ = librosa.load(f, sr=SR, mono=True)
    feat = embed(wav).reshape(1, -1)
    p = clf.predict_proba(sc.transform(feat))[0, 1]

    hi = hi + 1 if p >= RAISE_T else 0
    lo = lo + 1 if p < CLEAR_T else 0

    event = ""
    if not alert and hi >= NEED_RAISE:
        alert = True
        raised_at.append(i)
        event = "  *** ALERT RAISED ***"
    elif alert and lo >= NEED_CLEAR:
        alert = False
        cleared_at.append(i)
        event = "  --- alert cleared ---"

    if alert and truth == "real":
        false_alert_chunks += 1

    print(f"chunk {i:2d}  truth={truth:4s}  fake_conf={p:.2f}  "
          f"{'ALERT' if alert else 'ok   '}{event}")

print("\nSummary")
print("  alert raised at chunk(s):", raised_at or "never")
print("  alert cleared at chunk(s):", cleared_at or "never")
if raised_at:
    print(f"  detection delay: {raised_at[0] - first_fake} chunk(s) after fake began")
print(f"  real chunks shown while alert was active: {false_alert_chunks}")