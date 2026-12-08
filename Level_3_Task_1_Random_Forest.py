from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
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

# 3. Scale features after splitting to prevent data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train Random Forest classifier and run 5-fold cross-validation
model = RandomForestClassifier(n_estimators=100, random_state=42)
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="accuracy")
model.fit(X_train_scaled, y_train)

# 5. Evaluate predictions on the test set
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
weighted_f1 = f1_score(y_test, y_pred, average="weighted")
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

print(f"Dataset shape: {df.shape}")
print(f"Features used: {feature_cols}")
print(f"Number of trees: {model.n_estimators}")
print(f"5-Fold CV Mean Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print(f"Test Accuracy: {acc:.4f}")
print(f"Test Weighted F1-Score: {weighted_f1:.4f}")
print("\nFeature Importances:")
for feat, imp in sorted(
    zip(feature_cols, model.feature_importances_),
    key=lambda item: item[1],
    reverse=True,
):
    print(f"  {feat}: {imp:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 6. Save confusion matrix and feature importance plots
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
im = ax_cm.imshow(cm, cmap="Blues")
ax_cm.figure.colorbar(im, ax=ax_cm)

ax_cm.set_xticks(np.arange(len(model.classes_)))
ax_cm.set_yticks(np.arange(len(model.classes_)))
ax_cm.set_xticklabels(model.classes_, rotation=25, ha="right")
ax_cm.set_yticklabels(model.classes_)

for i in range(len(model.classes_)):
    for j in range(len(model.classes_)):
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
ax_cm.set_title("Random Forest Confusion Matrix")
plt.tight_layout()

cm_plot_path = output_dir / "level3_task1_random_forest_confusion_matrix.png"
plt.savefig(cm_plot_path, dpi=150)
plt.close(fig_cm)
print(f"Saved plot to {cm_plot_path}")

sorted_idx = np.argsort(model.feature_importances_)
fig_fi, ax_fi = plt.subplots(figsize=(7, 4))
ax_fi.barh(
    np.array(feature_cols)[sorted_idx],
    model.feature_importances_[sorted_idx],
    color="steelblue",
)
ax_fi.set_xlabel("Feature Importance")
ax_fi.set_title("Random Forest Feature Importances")
plt.tight_layout()

fi_plot_path = output_dir / "level3_task1_random_forest_feature_importance.png"
plt.savefig(fi_plot_path, dpi=150)
plt.close(fig_fi)
print(f"Saved plot to {fi_plot_path}")