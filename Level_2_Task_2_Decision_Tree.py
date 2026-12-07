from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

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

# 3. Scale features after splitting to prevent data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train pruned Decision Tree classifier and run 5-fold CV on training set
model = DecisionTreeClassifier(max_depth=3, random_state=42)
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="accuracy")
model.fit(X_train_scaled, y_train)

# 5. Evaluate on test set
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
weighted_f1 = f1_score(y_test, y_pred, average="weighted")
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

print(f"Dataset shape: {df.shape}")
print(f"Features used: {feature_cols}")
print(f"Tree depth: {model.get_depth()}, Leaves: {model.get_n_leaves()}")
print(f"5-Fold CV Mean Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print(f"Test Accuracy: {acc:.4f}")
print(f"Test Weighted F1-Score: {weighted_f1:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 6. Save confusion matrix and decision tree plots
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Greens")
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
ax.set_title("Decision Tree Confusion Matrix (max_depth=3)")
plt.tight_layout()

cm_plot_path = output_dir / "level2_task2_decision_tree_confusion_matrix.png"
plt.savefig(cm_plot_path, dpi=150)
plt.close(fig)
print(f"Saved plot to {cm_plot_path}")

fig_tree, ax_tree = plt.subplots(figsize=(12, 7))
plot_tree(
    model,
    filled=True,
    feature_names=feature_cols,
    class_names=list(model.classes_),
    ax=ax_tree,
)
ax_tree.set_title("Decision Tree Structure (max_depth=3)")
plt.tight_layout()

tree_plot_path = output_dir / "level2_task2_decision_tree_structure.png"
plt.savefig(tree_plot_path, dpi=150)
plt.close(fig_tree)
print(f"Saved plot to {tree_plot_path}")