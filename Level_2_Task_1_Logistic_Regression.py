from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load dataset and prepare features (X) and target (y)
csv_path = Path("iris.csv")
df = pd.read_csv(csv_path).dropna()

target_col = "species" if "species" in df.columns else df.columns[-1]
feature_cols = [
    col
    for col in df.select_dtypes(include=[np.number]).columns
    if col != target_col
]

X = df[feature_cols]
y = df[target_col].astype(str)

# 2. Split into 80% train and 20% test sets (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Scale features after splitting to avoid data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train Logistic Regression classifier and run 5-fold CV on training set
model = LogisticRegression(max_iter=200, random_state=42)
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="accuracy")
model.fit(X_train_scaled, y_train)

# 5. Evaluate on test set
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

print(f"Dataset shape: {df.shape}")
print(f"Features used: {feature_cols}")
print(f"5-Fold CV Mean Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print(f"Test Accuracy: {acc:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 6. Save confusion matrix plot
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Purples")
ax.figure.colorbar(im, ax=ax)

ax.set_xticks(np.arange(len(model.classes_)))
ax.set_yticks(np.arange(len(model.classes_)))
ax.set_xticklabels(model.classes_, rotation=25, ha="right")
ax.set_yticklabels(model.classes_)

for i in range(len(model.classes_)):
    for j in range(len(model.classes_)):
        ax.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            color="white" if cm[i, j] > cm.max() / 2 else "black",
        )

ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
ax.set_title("Logistic Regression Confusion Matrix")
plt.tight_layout()

plot_path = output_dir / "level2_task1_logistic_regression_confusion_matrix.png"
plt.savefig(plot_path, dpi=150)
print(f"Saved plot to {plot_path}")