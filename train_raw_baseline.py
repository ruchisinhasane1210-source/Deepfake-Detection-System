import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))


def load(split):
    d = np.load(os.path.join(HERE, f"raw_{split}.npz"))
    return d["X"], d["y"]


X_train, y_train = load("training")
X_val, y_val = load("validation")
X_test, y_test = load("testing")
print("Clips (train / val / test):", len(y_train), len(y_val), len(y_test))

feature_sets = {"40 MFCC means": 40, "80 (means + std)": 80}

best = None
for name, n in feature_sets.items():
    m = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    m.fit(X_train[:, :n], y_train)
    val_acc = accuracy_score(y_val, m.predict(X_val[:, :n]))
    print(f"{name:<18} validation accuracy: {val_acc * 100:.2f}%")
    if best is None or val_acc > best[0]:
        best = (val_acc, name, n, m)

_, best_name, n, model = best
print(f"\nChosen on validation: {best_name}")

y_pred = model.predict(X_test[:, :n])
acc = accuracy_score(y_test, y_pred)
print(f"=== Test accuracy, raw-audio baseline (for-rerec): {acc * 100:.2f}% ===\n")
print(classification_report(y_test, y_pred, target_names=["real", "fake"]))

joblib.dump({"model": model, "n_features": n}, os.path.join(HERE, "baseline_raw_rf.pkl"))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["real", "fake"], yticklabels=["real", "fake"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Raw-audio baseline (for-rerec) - Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(HERE, "raw_baseline_confusion_matrix.png"))
plt.show()