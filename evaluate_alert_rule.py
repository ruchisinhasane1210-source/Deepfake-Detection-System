import numpy as np, joblib

# ---------------- settings ----------------
N_CALLS = 1000
SEED = 0
# call layout: 10 real, 10 fake, 8 real  (0 = real, 1 = fake)
N_REAL_BEFORE, N_FAKE, N_REAL_AFTER = 10, 10, 8
FAKE_START, FAKE_END = N_REAL_BEFORE, N_REAL_BEFORE + N_FAKE   # 0-indexed [10, 20)

# each rule: name, raise_t, clear_t, need_raise, need_clear, window (chunks averaged)
RULES = [
    ("A: 0.70/0.40, 2/3, no smoothing", 0.70, 0.40, 2, 3, 1),
    ("B: 0.50/0.30, 2/3, no smoothing", 0.50, 0.30, 2, 3, 1),
    ("C: 0.50/0.30, 2/5, no smoothing", 0.50, 0.30, 2, 5, 1),
    ("D: 0.60/0.30, 2/3, smooth 3",     0.60, 0.30, 2, 3, 3),
    ("E: 0.50/0.25, 2/4, smooth 3",     0.50, 0.25, 2, 4, 3),
    ("F: 0.40/0.20, 2/4, smooth 3",     0.40, 0.20, 2, 4, 3),
]
# ------------------------------------------

bundle = joblib.load("w2v_model.joblib")       # trained on training + validation only
sc, clf = bundle["scaler"], bundle["clf"]
te = np.load("emb_testing.npz")
probs = clf.predict_proba(sc.transform(te["X"]))[:, 1]
y = te["y"]

real_idx = np.where(y == 0)[0]
fake_idx = np.where(y == 1)[0]
print(f"Test clips: {len(real_idx)} real, {len(fake_idx)} fake")
print(f"Per-clip at 0.50: fake caught = {(probs[fake_idx] >= 0.5).mean():.2f}, "
      f"real wrongly flagged = {(probs[real_idx] >= 0.5).mean():.2f}\n")

# build simulated calls
rng = np.random.default_rng(SEED)
calls = np.zeros((N_CALLS, N_REAL_BEFORE + N_FAKE + N_REAL_AFTER))
for c in range(N_CALLS):
    r = rng.choice(real_idx, N_REAL_BEFORE + N_REAL_AFTER, replace=False)
    f = rng.choice(fake_idx, N_FAKE, replace=False)
    calls[c] = np.concatenate([probs[r[:N_REAL_BEFORE]], probs[f], probs[r[N_REAL_BEFORE:]]])

def run_rule(p, raise_t, clear_t, need_raise, need_clear, window):
    alert, hi, lo = False, 0, 0
    out = []
    for i in range(len(p)):
        s = p[max(0, i - window + 1): i + 1].mean()
        hi = hi + 1 if s >= raise_t else 0
        lo = lo + 1 if s < clear_t else 0
        if not alert and hi >= need_raise:
            alert = True
        elif alert and lo >= need_clear:
            alert = False
        out.append(alert)
    return np.array(out)

print(f"{'rule':34s} {'detected':>9s} {'coverage':>9s} {'delay':>6s} {'false':>7s} {'linger':>7s}")
for name, rt, ct, nr, nc, w in RULES:
    alerts = np.array([run_rule(c, rt, ct, nr, nc, w) for c in calls])
    fake_part = alerts[:, FAKE_START:FAKE_END]
    detected = fake_part.any(axis=1)
    coverage = fake_part.mean()
    no_early = ~alerts[:, :FAKE_START].any(axis=1)
    ok = detected & no_early
    delay = fake_part[ok].argmax(axis=1).mean() if ok.any() else float("nan")
    false_alarm = alerts[:, :FAKE_START].any(axis=1).mean()
    linger = alerts[:, FAKE_END:].mean()
    print(f"{name:34s} {detected.mean():9.2f} {coverage:9.2f} {delay:6.2f} {false_alarm:7.2f} {linger:7.2f}")

print("\ndetected = share of calls where an alert was active at some point in the fake section")
print("coverage = share of fake chunks that had the alert active")
print("delay    = average chunks between fake start and alert (calls detected with no early alarm)")
print("false    = share of calls with an alert during the first 10 real chunks")
print("linger   = share of the final 8 real chunks that still had the alert on")