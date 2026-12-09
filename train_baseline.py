import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_parquet(r"D:\Ruchi\Ruchi_Study\SY_IT-E_Ruchi\EDI\archive (1)\ASVspoof2021_train_mfcc.parquet")

print("Label distribution:")
print(df['label'].value_counts())

# Balanced sample (up to 25,000 per class)
parts = [g.sample(min(len(g), 25000), random_state=42) for _, g in df.groupby('label')]
df_sample = pd.concat(parts)
print("\nSampled shape:", df_sample.shape)

X = df_sample.drop(columns=['label'])
y = df_sample['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train baseline Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Save the trained model for the real-time demo
joblib.dump(model, "baseline_rf.pkl")
print("\nModel saved as baseline_rf.pkl")

# Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n=== Baseline Random Forest Accuracy: {acc:.4f} ({acc*100:.2f}%) ===\n")
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Baseline Random Forest — Confusion Matrix')
plt.tight_layout()
plt.savefig('baseline_confusion_matrix.png')
plt.show()