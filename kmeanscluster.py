import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

# -----------------------
# 0) LOAD YOUR DATA (12 groups)
# -----------------------
CSV_PATH = "C:/Users/dusen/Documents/PhD/Studies/Stats/cluster_12_groups_dummies_zscores_final.csv"

df = pd.read_csv(CSV_PATH)

# Try to detect the ID/name column (the non-numeric label column)
# Most likely it's "group12" in your files.
candidate_id_cols = ["group12", "group", "Group", "New_Cultivar", "Cultivar", "name", "Label"]
id_col = next((c for c in candidate_id_cols if c in df.columns), None)

if id_col is None:
    # fallback: first non-numeric column
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if not non_numeric:
        raise ValueError("Couldn't find an ID column (non-numeric label).")
    id_col = non_numeric[0]

names = df[id_col].astype(str).tolist()

# Use ALL numeric columns as features
feature_cols = [c for c in df.columns if c != id_col and pd.api.types.is_numeric_dtype(df[c])]
if len(feature_cols) == 0:
    raise ValueError("No numeric feature columns found.")

X = df[feature_cols].to_numpy(float)

# -----------------------
# 1) K-MEANS CORE (manual) so we can see init+final centers
# -----------------------
def kmeans_once(X, k, init_centers, max_iter=300, tol=1e-8):
    centers = init_centers.copy()

    for it in range(max_iter):
        # squared euclidean distances to centers
        d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)

        new_centers = centers.copy()
        for j in range(k):
            members = X[labels == j]
            if len(members) > 0:
                new_centers[j] = members.mean(axis=0)
            # if empty cluster, keep old center

        shift = np.linalg.norm(new_centers - centers)
        centers = new_centers
        if shift < tol:
            break

    # SSE (within-cluster sum of squared distances)
    d2_final = ((X - centers[labels]) ** 2).sum()
    return labels, centers, d2_final, it + 1

# -----------------------
# 2) "JMP-like": many random starts, keep best SSE
# -----------------------
def kmeans_many_starts(X, k, n_starts=200, seed=0):
    rng = np.random.default_rng(seed)
    best = None

    for s in range(n_starts):
        init_idx = rng.choice(len(X), size=k, replace=False)
        init_centers = X[init_idx].copy()

        labels, centers, sse, n_iter = kmeans_once(X, k, init_centers)

        if (best is None) or (sse < best["sse"]):
            best = {
                "start": s + 1,
                "init_idx": init_idx,
                "init_centers": init_centers,
                "labels": labels,
                "centers": centers,
                "sse": sse,
                "n_iter": n_iter,
            }

    return best

# -----------------------
# 3) RUN
# -----------------------
k = 3           # <- choose your k
n_starts = 500  # <- more = more stable (JMP-like)

best = kmeans_many_starts(X, k=k, n_starts=n_starts, seed=0)

print(f"\nBest solution over {n_starts} random starts (k={k})")
print(f"Winning start #: {best['start']}")
print(f"Iterations to converge: {best['n_iter']}")
print(f"Best SSE (within-cluster SS): {best['sse']:.6f}")

print("\nInitial centers came from these rows:")
for j, idx in enumerate(best["init_idx"], start=1):
    print(f"  Center {j}: {names[idx]}")

init_df = pd.DataFrame(best["init_centers"], columns=feature_cols)
init_df.insert(0, "Cluster", np.arange(1, k+1))
print("\nInitial cluster centers (your standardized features):")
print(init_df.round(3).to_string(index=False))

final_df = pd.DataFrame(best["centers"], columns=feature_cols)
final_df.insert(0, "Cluster", np.arange(1, k+1))
print("\nFinal cluster centers (your standardized features):")
print(final_df.round(3).to_string(index=False))

# Membership table
out = df[[id_col]].copy()
out["Cluster"] = best["labels"] + 1

print("\nCluster membership:")
print(out.sort_values("Cluster").to_string(index=False))

print("\nNumber of cases in each cluster:")
print(out["Cluster"].value_counts().sort_index().to_string())

# -----------------------
# 4) ANOVA across clusters (variable importance)
# -----------------------
anova_rows = []
for v in feature_cols:
    groups = [df.loc[out["Cluster"] == c, v].values for c in range(1, k+1)]
    if any(len(g) == 0 for g in groups):
        anova_rows.append((v, np.nan, np.nan, "empty cluster -> ANOVA invalid"))
        continue
    F, p = stats.f_oneway(*groups)
    anova_rows.append((v, F, p, ""))

anova = (
    pd.DataFrame(anova_rows, columns=["Variable", "F", "p", "Note"])
    .sort_values("F", ascending=False)
)

print("\nANOVA by cluster (higher F = more separating):")
print(anova.to_string(index=False, float_format=lambda x: f"{x:.6g}"))

# Optional: save membership to CSV
# out.to_csv("kmeans_membership_k3.csv", index=False)

# -----------------------
# 5) CLUSTER MEANS TABLE
# -----------------------

# Attach cluster labels to full dataset
df_with_clusters = df.copy()
df_with_clusters["Cluster"] = best["labels"] + 1

# Compute cluster means (in standardized scale)
cluster_means = (
    df_with_clusters
    .groupby("Cluster")[feature_cols]
    .mean()
    .sort_index()
)

print("\nCluster Means (standardized values):")
print(cluster_means.round(3).to_string())

# -----------------------
# 6) PLOT CLUSTER MEANS PROFILE
# -----------------------

plt.figure(figsize=(14, 6))

for cluster_id in cluster_means.index:
    plt.plot(
        feature_cols,
        cluster_means.loc[cluster_id],
        marker='o',
        linewidth=2,
        label=f"Cluster {cluster_id}"
    )

plt.axhline(0, linestyle="--", linewidth=1)
plt.xticks(rotation=45, ha='right')
plt.ylabel("Standardized Mean (Z-score)")
plt.title("Cluster Means Profile Plot")
plt.legend()
plt.tight_layout()
plt.show()