# Real-time Deepfake Voice Call Detection

A real-time detector that listens to a call in 2-second chunks, scores each chunk as real or
AI-generated speech, and raises an alert when several consecutive chunks look fake.

**Approach:** frozen pretrained `facebook/wav2vec2-base` → mean-pooled embeddings from layers
4, 6, 8, 12 (3072 features) → standardise → logistic regression → alert rule over consecutive chunks.

## Results

Test split of the Fake-or-Real *re-recorded* set: 816 clips (408 real, 408 fake).
The test split is never used for training.

| Model | Accuracy | AUC | EER | Fake recall |
|---|---|---|---|---|
| MFCC + Random Forest (train + val) | 71.81% | 0.848 | 24.39% | 0.49 |
| CNN on mel-spectrograms | 62.99% | 0.815 | 26.72% | 0.30 |
| **wav2vec2 + augmentation (final)** | **87.13%** | **0.972** | **9.07%** | **0.77** |

95% bootstrap confidence intervals for the final model: accuracy 84.8–89.3%, AUC 0.96–0.98,
EER 7.1–11.2%.

**Call level** (1,000 simulated 28-chunk calls per class): 100% of fake calls flagged,
98.6% of real calls passed. **Speed:** about 180 ms per 2 s chunk on an 8-thread CPU
(real-time factor 0.09).

**Alert rule:** raise when 2 consecutive chunks score ≥ 0.50; clear after 3 consecutive chunks
below 0.30.

Findings: later wav2vec2 layers are worse (layer 12 AUC ≈ 0.73), and training on degraded copies of
the training clips raised fake recall from 0.68 to 0.81 in the layer experiment.

## Limitations

- One dataset, and "calls" are simulated by chaining independent clips; real calls have correlated
  chunks, so false-alarm rates may be higher.
- The model configuration and alert rule were chosen after looking at test-split results, so the
  figures are best-of-compared, not untouched estimates.
- Not tested on real phone-network audio (narrow-band codecs) or newer voice-cloning systems.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Windows is assumed (the demo uses `winsound`). Data locations are set in `config.py`; defaults match:

```
EDI/for-rerec/for-rerecorded/{training,validation,testing}/{real,fake}/   Fake-or-Real, re-recorded version
EDI/archive (1)/ASVspoof2021_train_mfcc.parquet                         early MFCC prototype only
```

Override with the `FOR_RERECORDED_DIR` / `ASV_PARQUET` environment variables. Datasets and trained
models are not stored in the repo (see `.gitignore`).

## Reproduce, in order

| Step | Script | Produces |
|---|---|---|
| 1 | `extract_embeddings.py` | wav2vec2 features `emb_{training,validation,testing}.npz` |
| 2 | `augment_embeddings.py` | features of degraded copies of the training clips |
| 3 | `train_embeddings_v2.py`, `train_augmented.py` | layer/model/augmentation comparison |
| 4 | `train_final.py` | `w2v_model.joblib` (final model) |
| 5 | `evaluate_model.py` | clip-level and call-level metrics, confidence intervals, plots |
| 6 | `evaluate_alert_rule.py` | comparison of alert rules |
| 7 | `measure_latency.py` | per-chunk processing time |

Baselines: `extract_features.py` → `train_raw_baseline.py` / `improve_baseline.py` (Random Forest on
MFCC) and `train_cnn.py` (CNN; needs tensorflow). `domain_shift_check.py` and `audio_stats.py`
show why the re-recorded test split is harder than the training split.

## Demos

- `live_alert_demo.py` — window with three modes: live microphone, simulated real call, simulated fake call.
- `realtime_demo_w2v.py` — command-line simulated call with the final model (prints per-chunk scores and alert events).
- `realtime_demo.py`, `train_baseline.py` — the first prototype on ASVspoof MFCC features (`realtime_demo_plot.png` comes from this older demo).

Other scripts (`inspect_*.py`, `test_setup.py`, `analyze_embeddings.py`) are exploration helpers.
