from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# 1. Load dataset and select numerical features for clustering
csv_path = Path("iris.csv")
df = pd.read_csv(csv_path).dropna()

target_col = "species" if "species" in df.columns else None
feature_cols = [
    col
    for col in df.select_dtypes(include=[np.number]).columns
    if col != target_col
]

X = df[feature_cols]

# 2. Standardize features before distance-based K-Means clustering
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Evaluate k values using elbow inertia and silhouette score
k_range = range(2, 7)
inertias = []
silhouettes = []

for k in k_range:
    km_temp = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels_temp = km_temp.fit_predict(X_scaled)
    inertias.append(km_temp.inertia_)
    silhouettes.append(silhouette_score(X_scaled, labels_temp))

best_k = list(k_range)[int(np.argmax(silhouettes))]

# 4. Fit final K-Means model with best_k
model = KMeans(n_clusters=best_k, n_init=10, random_state=42)
clusters = model.fit_predict(X_scaled)
df_clustered = df.copy()
df_clustered["cluster"] = clusters

print(f"Dataset shape: {df.shape}")
print(f"Features used: {feature_cols}")
print(f"Silhouette scores (k=2..6): {[round(s, 4) for s in silhouettes]}")
print(f"Selected k (highest silhouette): {best_k}")
print(f"Final Inertia: {model.inertia_:.4f}")
print("\nCluster counts:")
print(df_clustered["cluster"].value_counts().sort_index())

if target_col is not None:
    ari = adjusted_rand_score(df[target_col].astype(str), clusters)
    print(f"\nAdjusted Rand Index vs {target_col} (evaluation check): {ari:.4f}")
    print(pd.crosstab(df[target_col], clusters, rownames=[target_col], colnames=["cluster"]))

# 5. Save elbow curve and 2D PCA cluster visualization
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

fig_elbow, ax_elbow = plt.subplots(figsize=(6, 4))
ax_elbow.plot(list(k_range), inertias, marker="o")
ax_elbow.set_xlabel("Number of Clusters (k)")
ax_elbow.set_ylabel("Inertia (WCSS)")
ax_elbow.set_title("K-Means Elbow Method")
plt.tight_layout()

elbow_path = output_dir / "level2_task3_kmeans_elbow.png"
plt.savefig(elbow_path, dpi=150)
plt.close(fig_elbow)
print(f"Saved plot to {elbow_path}")

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

fig_pca, ax_pca = plt.subplots(figsize=(7, 5))
scatter = ax_pca.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap="viridis", edgecolor="k", s=50)
ax_pca.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% var)")
ax_pca.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% var)")
ax_pca.set_title(f"K-Means Clusters in 2D PCA Space (k={best_k})")
ax_pca.legend(*scatter.legend_elements(), title="Cluster")
plt.tight_layout()

pca_path = output_dir / "level2_task3_kmeans_clusters.png"
plt.savefig(pca_path, dpi=150)
plt.close(fig_pca)
print(f"Saved plot to {pca_path}")