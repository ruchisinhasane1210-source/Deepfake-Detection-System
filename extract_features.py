import os
import random
import time
import numpy as np
import librosa
from joblib import Parallel, delayed

# ---------------- Settings ----------------
# ROOT must be the folder that directly contains: testing, training, validation
ROOT = r"D:\Ruchi\Ruchi_Study\SY_IT-E_Ruchi\EDI\for-rerec\for-rerecorded"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SR = 16000                      # target sample rate
CLIP_SECONDS = 2.0              # for-rerec clips are 2 s long
N_SAMPLES = int(SR * CLIP_SECONDS)
N_MFCC = 40
N_MELS = 64
MAX_FILES_PER_SPLIT = None       # quick test run. Set to None for the full run
SPLITS = ["training", "validation", "testing"]
AUDIO_EXT = (".wav", ".flac", ".mp3")


def find_files(split):
    """Return (path, label) pairs. Label comes from the folder name: fake=1, real=0."""
    split_dir = os.path.join(ROOT, split)
    items = []
    for folder, _, files in os.walk(split_dir):
        for f in files:
            if f.lower().endswith(AUDIO_EXT):
                path = os.path.join(folder, f)
                parts = os.path.relpath(path, split_dir).lower().split(os.sep)
                if any("fake" in p for p in parts):
                    items.append((path, 1))
                elif any("real" in p for p in parts):
                    items.append((path, 0))
    return items


def preprocess(path):
    y, _ = librosa.load(path, sr=SR, mono=True)          # load + resample to 16 kHz
    y, _ = librosa.effects.trim(y, top_db=30)            # trim silence at the edges
    peak = np.max(np.abs(y)) if len(y) else 0
    if peak > 0:
        y = y / peak                                     # normalise volume
    if len(y) < N_SAMPLES:
        y = np.pad(y, (0, N_SAMPLES - len(y)))           # pad short clips
    return y[:N_SAMPLES]                                 # crop long clips


def extract(path):
    try:
        y = preprocess(path)
        mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC)
        feats = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
        mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024,
                                             hop_length=512, n_mels=N_MELS)
        mel_db = librosa.power_to_db(mel, ref=np.max).astype(np.float16)
        return feats.astype(np.float32), mel_db
    except Exception:
        return None


if __name__ == "__main__":
    all_items = {s: find_files(s) for s in SPLITS}

    print("Files found:")
    for s, items in all_items.items():
        n_fake = sum(label for _, label in items)
        print(f"  {s:<11}: {len(items):>6} files  ({len(items) - n_fake} real, {n_fake} fake)")

    if sum(len(v) for v in all_items.values()) == 0:
        raise SystemExit("No audio found. Check that ROOT points to the folder "
                         "that directly contains testing, training and validation.")

    for split, items in all_items.items():
        random.Random(0).shuffle(items)
        if MAX_FILES_PER_SPLIT:
            items = items[:MAX_FILES_PER_SPLIT]

        t0 = time.time()
        results = Parallel(n_jobs=-1, verbose=5)(delayed(extract)(p) for p, _ in items)

        X, M, y, bad = [], [], [], 0
        for (_, label), r in zip(items, results):
            if r is None:
                bad += 1
                continue
            X.append(r[0])
            M.append(r[1])
            y.append(label)

        out = os.path.join(OUT_DIR, f"raw_{split}.npz")
        np.savez_compressed(out, X=np.array(X), mel=np.array(M), y=np.array(y))
        print(f"{split}: saved {len(y)} clips to {out} "
              f"(skipped {bad}) in {time.time() - t0:.0f} s")

    print("\nDone.")