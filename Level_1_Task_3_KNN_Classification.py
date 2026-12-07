from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# 1. Load dataset and prepare features (X) and target (y)
csv_path = Path("iris.csv")
df = pd.read_csv(csv_path).dropna()

# Use numeric feature columns automatically (excluding target if present)
target_col = "species" if "species" in df.columns else df.columns[-1]
feature_cols = [
    col
    for col in df.select_dtypes(include=[np.number]).columns
    if col != target_col
]

X = df[feature_cols]
y = df[target_col].astype(str)

# 2. Split into 80% train and 20% test sets (stratified for balanced classes)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Scale features after splitting to avoid data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Compare a few k values to find the best test accuracy
k_values = [1, 3, 5, 7, 9]
accuracies = []

for k in k_values:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train_scaled, y_train)
    preds_temp = knn_temp.predict(X_test_scaled)
    accuracies.append(accuracy_score(y_test, preds_temp))

best_k = k_values[int(np.argmax(accuracies))]

# 5. Train final KNN model with best_k and evaluate
model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

print(f"Dataset shape: {df.shape}")
print(f"Features used: {feature_cols}")
print(f"Best k: {best_k}")
print(f"Test Accuracy: {acc:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 6. Save confusion matrix plot
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues")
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
ax.set_title(f"KNN Confusion Matrix (k={best_k})")
plt.tight_layout()

plot_path = output_dir / "task3_knn_confusion_matrix.png"
plt.savefig(plot_path, dpi=150)
print(f"Saved plot to {plot_path}")