import os
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ---------------- Settings ----------------
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "baseline_rf.pkl")
PARQUET = r"D:\Ruchi\Ruchi_Study\SY_IT-E_Ruchi\EDI\archive (1)\ASVspoof2021_train_mfcc.parquet"

THRESHOLD = 0.70        # fake-confidence needed to count a chunk as suspicious
CONSECUTIVE = 2         # suspicious chunks in a row needed to raise the alert
CLEAR_AFTER = 2         # calm chunks in a row needed to clear the alert
CHUNK_SECONDS = 3       # assumed length of one chunk (for the delay estimate)
DELAY = 0.4             # pause between chunks so it looks like a live call

# Simulated call: (what the chunks really are, how many)
CALL_SCRIPT = [("real", 10), ("fake", 10), ("real", 8)]

# ---------------- Load model and data ----------------
if not os.path.exists(MODEL_PATH):
    raise SystemExit("baseline_rf.pkl not found. Run train_baseline.py first.")

model = joblib.load(MODEL_PATH)
df = pd.read_parquet(PARQUET)

# Recreate the same held-out test split used in training, so the demo
# runs on rows the model has not seen
parts = [g.sample(min(len(g), 25000), random_state=42) for _, g in df.groupby("label")]
sample = pd.concat(parts)
X = sample.drop(columns=["label"])
y = sample["label"]
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pools = {
    "real": X_test[y_test == "real"].sample(frac=1, random_state=1),
    "fake": X_test[y_test == "fake"].sample(frac=1, random_state=1),
}
used = {"real": 0, "fake": 0}

# Build the call: one row stands in for one audio chunk
chunks, truth = [], []
for label, n in CALL_SCRIPT:
    for _ in range(n):
        chunks.append(pools[label].iloc[used[label]])
        used[label] += 1
        truth.append(label)

fake_col = list(model.classes_).index("fake")

# ---------------- Replay the call ----------------
print("=" * 70)
print(" SIMULATED CALL - real-time deepfake alert demo")
print(f" Alert rule: fake-confidence >= {THRESHOLD*100:.0f}% for {CONSECUTIVE}+ chunks in a row")
print("=" * 70)

probs = []
streak = calm = 0
alert_on = False
first_alert_chunk = None
alert_chunks = []

for i, (row, actual) in enumerate(zip(chunks, truth), start=1):
    p = model.predict_proba(row.to_frame().T)[0][fake_col]
    probs.append(p)

    if p >= THRESHOLD:
        streak += 1
        calm = 0
    else:
        calm += 1
        streak = 0

    bar = "#" * int(p * 20)
    print(f"Chunk {i:02d} | actual: {actual:<4} | fake: {p*100:5.1f}% | {bar:<20}")

    if streak >= CONSECUTIVE and not alert_on:
        alert_on = True
        if first_alert_chunk is None:
            first_alert_chunk = i
        print("\n   !!! ALERT: This voice may be AI-generated. Be careful !!!\n")
    if calm >= CLEAR_AFTER and alert_on:
        alert_on = False
        print("   (alert cleared - voice looks genuine again)\n")
    if alert_on:
        alert_chunks.append(i)

    time.sleep(DELAY)

# ---------------- Summary ----------------
fake_start = CALL_SCRIPT[0][1] + 1
fake_end = CALL_SCRIPT[0][1] + CALL_SCRIPT[1][1]
false_alert_chunks = [c for c in alert_chunks if c < fake_start or c > fake_end]

print("\n" + "=" * 70)
print(" SUMMARY")
print("=" * 70)
print(f"Fake voice starts at chunk {fake_start}")
if first_alert_chunk is None:
    print("No alert was raised.")
else:
    delay_chunks = first_alert_chunk - fake_start + 1
    print(f"First alert at chunk {first_alert_chunk} "
          f"(delay: {delay_chunks} chunks, about {delay_chunks * CHUNK_SECONDS} s at {CHUNK_SECONDS} s per chunk)")
print(f"Chunks with the alert wrongly active (during real speech): {len(false_alert_chunks)}")

# ---------------- Plot ----------------
plt.figure(figsize=(10, 4))
x = list(range(1, len(probs) + 1))
plt.plot(x, [p * 100 for p in probs], marker="o", label="Fake confidence")
plt.axhline(THRESHOLD * 100, color="red", linestyle="--", label=f"Threshold ({THRESHOLD*100:.0f}%)")
plt.axvspan(fake_start - 0.5, fake_end + 0.5, color="orange", alpha=0.2, label="Actual fake segment")
if first_alert_chunk:
    plt.axvline(first_alert_chunk, color="black", linestyle=":", label="Alert raised")
plt.xlabel("Chunk number")
plt.ylabel("Fake confidence (%)")
plt.title("Simulated call: rolling fake-confidence and alert")
plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
plt.tight_layout()
plt.savefig(os.path.join(HERE, "realtime_demo_plot.png"), dpi=150)
plt.show()