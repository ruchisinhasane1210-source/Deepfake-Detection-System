import os, glob
import numpy as np, librosa
from scipy.signal import butter, sosfilt
from w2v_utils import embed, SR

# ---------------- settings ----------------
ROOT = r"D:\Ruchi\Ruchi_Study\SY_IT-E_Ruchi\EDI\for-rerec\for-rerecorded"       # <-- same ROOT line as in extract_embeddings.py
LIMIT = None                   # set to 20 for a quick test, then back to None
SEED = 0
# ------------------------------------------

rng = np.random.default_rng(SEED)

def degrade(wav):
    """Make the clip sound like a lower-quality, re-recorded version."""
    # 1) random loudness change
    wav = wav * 10 ** (rng.uniform(-3, 6) / 20)
    # 2) band-limit: low-pass (like a phone / small speaker), sometimes high-pass too
    if rng.random() < 0.8:
        cutoff = rng.uniform(3000, 5000)
        wav = sosfilt(butter(4, cutoff, btype="low", fs=SR, output="sos"), wav)
    if rng.random() < 0.5:
        cutoff = rng.uniform(100, 300)
        wav = sosfilt(butter(2, cutoff, btype="high", fs=SR, output="sos"), wav)
    # 3) background noise at a random signal-to-noise ratio
    if rng.random() < 0.7:
        snr_db = rng.uniform(10, 30)
        power = np.mean(wav ** 2) + 1e-10
        noise = rng.normal(0, np.sqrt(power / 10 ** (snr_db / 10)), len(wav))
        wav = wav + noise
    # 4) peak-normalize, as in the original pipeline
    return (wav / (np.max(np.abs(wav)) + 1e-9)).astype(np.float32)

for label, cls in enumerate(["real", "fake"]):          # real=0, fake=1
    out = f"emb_aug_{cls}.npz"
    if os.path.exists(out):
        print(f"{out} already exists, skipping")
        continue
    files = sorted(glob.glob(os.path.join(ROOT, "training", cls, "*.wav")))
    if LIMIT:
        files = files[:LIMIT]
    if not files:
        raise SystemExit(f"No files found in {os.path.join(ROOT, 'training', cls)}. Check ROOT.")
    X = []
    for i, f in enumerate(files):
        wav, _ = librosa.load(f, sr=SR, mono=True)
        X.append(embed(degrade(wav)))
        if (i + 1) % 500 == 0:
            print("training", cls, i + 1, "/", len(files))
    X = np.array(X)
    np.savez(out, X=X, y=np.full(len(X), label))
    print("saved", out, X.shape)