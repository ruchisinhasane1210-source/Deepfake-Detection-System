"""How long does the detector take to analyse one 2-second chunk?

A "real-time" claim only holds if processing a chunk takes less than the chunk's
own length (2 s). This script measures that on your machine.

Run from the EDI folder:  python measure_latency.py
"""
import time
import numpy as np
import joblib
import torch

print("Loading wav2vec2 model...")
from w2v_utils import embed, SR, CLIP

N_WARMUP = 3
N_RUNS = 50
CHUNK_SECONDS = CLIP / SR

bundle = joblib.load("w2v_model.joblib")
sc, clf = bundle["scaler"], bundle["clf"]

# Latency does not depend on what the audio sounds like, so random noise is fine.
rng = np.random.default_rng(0)
wavs = [rng.normal(0, 0.1, CLIP).astype(np.float32) for _ in range(N_WARMUP + N_RUNS)]

t_embed, t_total = [], []
for i, wav in enumerate(wavs):
    t0 = time.perf_counter()
    feat = embed(wav).reshape(1, -1)
    t1 = time.perf_counter()
    clf.predict_proba(sc.transform(feat))
    t2 = time.perf_counter()
    if i >= N_WARMUP:                      # skip warm-up runs (first calls are slower)
        t_embed.append(t1 - t0)
        t_total.append(t2 - t0)

t_embed, t_total = np.array(t_embed), np.array(t_total)
print(f"\nDevice            : CPU ({torch.get_num_threads()} threads)")
print(f"Chunk length      : {CHUNK_SECONDS:.1f} s of audio")
print(f"wav2vec2 embedding: mean {t_embed.mean() * 1000:6.0f} ms")
print(f"Whole chunk       : mean {t_total.mean() * 1000:6.0f} ms | "
      f"95th percentile {np.percentile(t_total, 95) * 1000:6.0f} ms | "
      f"max {t_total.max() * 1000:6.0f} ms")
rtf = t_total.mean() / CHUNK_SECONDS
print(f"Real-time factor  : {rtf:.3f}  (below 1.0 means faster than real time)")
print("Verdict           :", "keeps up with live audio" if rtf < 1 else "TOO SLOW for live audio")
