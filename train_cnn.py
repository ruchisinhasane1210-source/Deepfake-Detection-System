import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, recall_score

tf.keras.utils.set_random_seed(42)
HERE = os.path.dirname(os.path.abspath(__file__))

EPOCHS = 40
BATCH = 64

# Random Forest results on the same test set (from improve_baseline.py), for comparison
RF = {"acc": 71.57, "auc": 0.836, "eer": 26.84, "fake_recall": 0.49, "real_recall": 0.94}


def load(split):
    d = np.load(os.path.join(HERE, f"raw_{split}.npz"))
    return d["mel"].astype("float32"), d["y"].astype("float32")


X_tr, y_tr = load("training")
X_va, y_va = load("validation")
X_te, y_te = load("testing")          # labels: 0 = real, 1 = fake

# Normalise with statistics from the training set only
mean, std = X_tr.mean(), X_tr.std()
X_tr, X_va, X_te = [((x - mean) / std)[..., None] for x in (X_tr, X_va, X_te)]
N_MELS, N_FRAMES = X_tr.shape[1], X_tr.shape[2]
print("Input shape:", X_tr.shape[1:], "| clips (train/val/test):", len(y_tr), len(y_va), len(y_te))


def augment(x, y):
    """Light augmentation: time shift, frequency mask, time mask, small noise."""
    x = tf.roll(x, tf.random.uniform([], -8, 9, dtype=tf.int32), axis=1)

    f = tf.random.uniform([], 0, 9, dtype=tf.int32)
    f0 = tf.random.uniform([], 0, N_MELS - f + 1, dtype=tf.int32)
    fr = tf.range(N_MELS)
    x = tf.where(((fr >= f0) & (fr < f0 + f))[:, None, None], 0.0, x)

    t = tf.random.uniform([], 0, 11, dtype=tf.int32)
    t0 = tf.random.uniform([], 0, N_FRAMES - t + 1, dtype=tf.int32)
    tr = tf.range(N_FRAMES)
    x = tf.where(((tr >= t0) & (tr < t0 + t))[None, :, None], 0.0, x)

    x = x + tf.random.normal(tf.shape(x), stddev=0.05)
    return x, y


train_ds = (tf.data.Dataset.from_tensor_slices((X_tr, y_tr))
            .shuffle(len(y_tr), seed=42)
            .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(BATCH).prefetch(tf.data.AUTOTUNE))
val_ds = tf.data.Dataset.from_tensor_slices((X_va, y_va)).batch(BATCH)


def build_model():
    layers = [tf.keras.layers.Input(shape=(N_MELS, N_FRAMES, 1))]
    for filters in (16, 32, 64):
        layers += [
            tf.keras.layers.Conv2D(filters, 3, padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(),
            tf.keras.layers.MaxPooling2D(2),
        ]
    layers += [
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ]
    return tf.keras.Sequential(layers)


model = build_model()
model.summary()
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
)

# Early stopping watches the validation AUC. The test set is NOT used for any decision.
early = tf.keras.callbacks.EarlyStopping(
    monitor="val_auc", mode="max", patience=6, restore_best_weights=True)

history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
                    callbacks=[early], shuffle=False, verbose=2)

model.save(os.path.join(HERE, "cnn_melspec.keras"))


def eer(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return (fpr[i] + fnr[i]) / 2


# ---------------- One final evaluation on the test set ----------------
p = model.predict(X_te, batch_size=BATCH, verbose=0).ravel()
pred = (p >= 0.5).astype(int)
cnn = {
    "acc": accuracy_score(y_te, pred) * 100,
    "auc": roc_auc_score(y_te, p),
    "eer": eer(y_te, p) * 100,
    "fake_recall": recall_score(y_te, pred, pos_label=1),
    "real_recall": recall_score(y_te, pred, pos_label=0),
}
np.save(os.path.join(HERE, "cnn_test_scores.npy"), p)

print("\n=== Test set (for-rerec), same protocol for both models ===")
print(f"{'':<16}{'Acc %':>8}{'AUC':>8}{'EER %':>8}{'Fake rec':>10}{'Real rec':>10}")
for name, r in (("Random Forest", RF), ("CNN (mel-spec)", cnn)):
    print(f"{name:<16}{r['acc']:>8.2f}{r['auc']:>8.3f}{r['eer']:>8.2f}"
          f"{r['fake_recall']:>10.2f}{r['real_recall']:>10.2f}")

# ---------------- Training curves ----------------
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["loss"], label="train")
ax[0].plot(history.history["val_loss"], label="validation")
ax[0].set_title("Loss")
ax[0].set_xlabel("Epoch")
ax[0].legend()
ax[1].plot(history.history["auc"], label="train")
ax[1].plot(history.history["val_auc"], label="validation")
ax[1].set_title("AUC")
ax[1].set_xlabel("Epoch")
ax[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(HERE, "cnn_training_curves.png"), dpi=150)
plt.show()
