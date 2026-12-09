import os, glob, numpy as np, torch, librosa
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

ROOT = r"D:\Ruchi\Ruchi_Study\SY_IT-E_Ruchi\EDI\for-rerec\for-rerecorded"      # <-- change this
MODEL = "facebook/wav2vec2-base"
SR = 16000
CLIP = 2 * SR                    # 2 seconds
LAYERS = [4, 6, 8, 12]           # we save several layers and compare later
LIMIT = None                  # set to 20 for a quick test run, then back to None

fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL)
model = Wav2Vec2Model.from_pretrained(MODEL).eval()

for split in ["training", "validation", "testing"]:
    X, y = [], []
    for label, cls in enumerate(["real", "fake"]):      # real=0, fake=1
        files = sorted(glob.glob(os.path.join(ROOT, split, cls, "*.wav")))
        if LIMIT:
            files = files[:LIMIT]
        for i, f in enumerate(files):
            wav, _ = librosa.load(f, sr=SR, mono=True)
            wav = np.pad(wav, (0, max(0, CLIP - len(wav))))[:CLIP]
            inputs = fe(wav, sampling_rate=SR, return_tensors="pt")
            with torch.no_grad():
                hs = model(**inputs, output_hidden_states=True).hidden_states
            # average over time for each chosen layer, then join them
            feat = np.concatenate([hs[l][0].mean(0).numpy() for l in LAYERS])
            X.append(feat)
            y.append(label)
            if (i + 1) % 500 == 0:
                print(split, cls, i + 1, "/", len(files))
    np.savez(f"emb_{split}.npz", X=np.array(X), y=np.array(y))
    print("saved", split, np.array(X).shape)