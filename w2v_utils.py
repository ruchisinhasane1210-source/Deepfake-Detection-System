import numpy as np, torch, librosa
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

MODEL = "facebook/wav2vec2-base"
SR = 16000
CLIP = 2 * SR
LAYERS = [4, 6, 8, 12]
DIM = 768

fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL)
model = Wav2Vec2Model.from_pretrained(MODEL).eval()

def embed(wav):
    """wav: 1-D float array at 16 kHz. Returns 3072 features (4 layers x 768)."""
    wav = np.pad(wav, (0, max(0, CLIP - len(wav))))[:CLIP]
    inputs = fe(wav, sampling_rate=SR, return_tensors="pt")
    with torch.no_grad():
        hs = model(**inputs, output_hidden_states=True).hidden_states
    return np.concatenate([hs[l][0].mean(0).numpy() for l in LAYERS])