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
from sklearn.svm import SVC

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

# 3. Scale features after splitting (SVMs are sensitive to feature scale)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train and compare Linear and RBF SVM classifiers
kernels = ["linear", "rbf"]
results = {}

print(f"Dataset shape: {df.shape}")
print(f"Features used: {feature_cols}\n")

for kernel in kernels:
    clf = SVC(kernel=kernel, C=1.0, gamma="scale", random_state=42)
    cv_scores = cross_val_score(
        clf, X_train_scaled, y_train, cv=5, scoring="accuracy"
    )
    clf.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)

    results[kernel] = {
        "model": clf,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "test_acc": acc,
        "weighted_f1": weighted_f1,
        "cm": cm,
        "y_pred": y_pred,
    }

    print(f"--- Kernel: {kernel} ---")
    print(f"5-Fold CV Mean Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test Weighted F1-Score: {weighted_f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

best_kernel = max(
    kernels,
    key=lambda k: (results[k]["test_acc"], results[k]["cv_mean"]),
)
best_res = results[best_kernel]
print(
    f"Best Kernel: {best_kernel} "
    f"(5-Fold CV Mean Acc: {best_res['cv_mean']:.4f}, "
    f"Test Acc: {best_res['test_acc']:.4f}, "
    f"Weighted F1: {best_res['weighted_f1']:.4f})"
)

# 5. Save confusion matrix plot for best kernel and 2D decision boundary comparison
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

cm = best_res["cm"]
classes = best_res["model"].classes_

fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
im = ax_cm.imshow(cm, cmap="Purples")
ax_cm.figure.colorbar(im, ax=ax_cm)

ax_cm.set_xticks(np.arange(len(classes)))
ax_cm.set_yticks(np.arange(len(classes)))
ax_cm.set_xticklabels(classes, rotation=25, ha="right")
ax_cm.set_yticklabels(classes)

for i in range(len(classes)):
    for j in range(len(classes)):
        ax_cm.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            color="white" if cm[i, j] > cm.max() / 2 else "black",
        )

ax_cm.set_xlabel("Predicted Label")
ax_cm.set_ylabel("True Label")
ax_cm.set_title(f"SVM Confusion Matrix ({best_kernel} kernel)")
plt.tight_layout()

cm_plot_path = output_dir / "level3_task2_svm_confusion_matrix.png"
plt.savefig(cm_plot_path, dpi=150)
plt.close(fig_cm)
print(f"Saved plot to {cm_plot_path}")

# 2D decision boundary comparison using the first two numeric features
two_feat_cols = feature_cols[:2]
X_2d = df[two_feat_cols].to_numpy()
unique_classes = np.array(sorted(y.unique()))
class_to_idx = {label: idx for idx, label in enumerate(unique_classes)}
y_2d = np.array([class_to_idx[label] for label in y])

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X_2d, y_2d, test_size=0.2, random_state=42, stratify=y_2d
)
scaler_2d = StandardScaler()
X2_train_s = scaler_2d.fit_transform(X2_train)
X2_test_s = scaler_2d.transform(X2_test)

fig_db, axes = plt.subplots(1, 2, figsize=(12, 5))
x_min, x_max = X2_train_s[:, 0].min() - 1, X2_train_s[:, 0].max() + 1
y_min, y_max = X2_train_s[:, 1].min() - 1, X2_train_s[:, 1].max() + 1
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200),
)
grid_points = np.c_[xx.ravel(), yy.ravel()]

for ax, kernel in zip(axes, kernels):
    clf_2d = SVC(kernel=kernel, C=1.0, gamma="scale", random_state=42)
    clf_2d.fit(X2_train_s, y2_train)
    z_grid = clf_2d.predict(grid_points).reshape(xx.shape)

    ax.contourf(xx, yy, z_grid, alpha=0.3, cmap="viridis")
    scatter = ax.scatter(
        X2_test_s[:, 0],
        X2_test_s[:, 1],
        c=y2_test,
        cmap="viridis",
        edgecolor="k",
        s=50,
    )
    ax.set_xlabel(f"{two_feat_cols[0]} (scaled)")
    ax.set_ylabel(f"{two_feat_cols[1]} (scaled)")
    ax.set_title(f"SVM Decision Boundary ({kernel})")
    ax.legend(
        handles=scatter.legend_elements()[0],
        labels=list(unique_classes),
        title="Species",
        loc="best",
    )

plt.tight_layout()
db_plot_path = output_dir / "level3_task2_svm_decision_boundary.png"
plt.savefig(db_plot_path, dpi=150)
plt.close(fig_db)
print(f"Saved plot to {db_plot_path}")