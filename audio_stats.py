import os
import random
from collections import Counter
import numpy as np
import soundfile as sf

# ROOT must be the folder that directly contains: testing, training, validation
ROOT = r"D:\Ruchi\Ruchi_Study\SY_IT-E_Ruchi\EDI\for-rerec\for-rerecorded"
N_PER_GROUP = 150                 # clips sampled per split and class
SPLITS = ["training", "validation", "testing"]
EXT = (".wav", ".flac", ".mp3")


def find(split):
    split_dir = os.path.join(ROOT, split)
    out = {"real": [], "fake": []}
    for folder, _, files in os.walk(split_dir):
        for f in files:
            if f.lower().endswith(EXT):
                path = os.path.join(folder, f)
                parts = os.path.relpath(path, split_dir).lower().split(os.sep)
                if any("fake" in p for p in parts):
                    out["fake"].append(path)
                elif any("real" in p for p in parts):
                    out["real"].append(path)
    return out


def stats(path):
    y, sr = sf.read(path, always_2d=True)
    ch = y.shape[1]
    y = y.mean(axis=1)
    peak = np.max(np.abs(y)) + 1e-12
    rms = np.sqrt(np.mean(y ** 2)) + 1e-12
    spec = np.abs(np.fft.rfft(y)) ** 2
    freqs = np.fft.rfftfreq(len(y), 1 / sr)
    high = 100 * spec[freqs >= 4000].sum() / (spec.sum() + 1e-12)
    return sr, ch, len(y) / sr, 20 * np.log10(peak), 20 * np.log10(rms), high


print("Measured on the ORIGINAL files, before any resampling or normalising\n")
print(f"{'split':<11}{'class':<6}{'sample rates':<24}{'channels':<10}"
      f"{'dur s':>7}{'peak dB':>9}{'rms dB':>8}{'%>4kHz':>8}")

rng = random.Random(0)
for split in SPLITS:
    groups = find(split)
    for label in ("real", "fake"):
        paths = groups[label]
        rng.shuffle(paths)
        rows = []
        for p in paths[:N_PER_GROUP]:
            try:
                rows.append(stats(p))
            except Exception:
                pass
        if not rows:
            print(f"{split:<11}{label:<6}(no readable files)")
            continue
        srs = Counter(r[0] for r in rows)
        chs = Counter(r[1] for r in rows)
        m = np.mean([r[2:] for r in rows], axis=0)
        sr_txt = ",".join(f"{k}:{v}" for k, v in sorted(srs.items()))
        ch_txt = ",".join(f"{k}:{v}" for k, v in sorted(chs.items()))
        print(f"{split:<11}{label:<6}{sr_txt:<24}{ch_txt:<10}"
              f"{m[0]:>7.2f}{m[1]:>9.1f}{m[2]:>8.1f}{m[3]:>8.1f}")
