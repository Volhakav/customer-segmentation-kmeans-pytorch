import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

# =========================
# 1. Wczytanie i Analiza Danych
# =========================
data = pd.read_csv("Mall_Customers.csv")

print("Pierwsze wiersze danych:")
print(data.head())

print("\nPodstawowe informacje o danych:")
print(data.info())

print("\nStatystyki opisowe:")
print(data.describe())

print("\nBrakujące wartości:")
print(data.isnull().sum())

# Wizualizacja korelacji
sns.pairplot(data[["Age", "Annual Income (k$)", "Spending Score (1-100)"]])
plt.suptitle("Analiza korelacji cech wejściowych", y=1.02)
plt.show()

# =========================
# 2. Preprocessing
# =========================
features = data[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

# =========================
# 3. Implementacja K-MEANS w PyTorch
# =========================
class KMeansPyTorch:
    def __init__(self, n_clusters=3, max_iter=100, tol=1e-4, random_state=0):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids = None
        self.labels = None

    def fit(self, X):
        torch.manual_seed(self.random_state)

        # Losowa inicjalizacja centroidów
        perm = torch.randperm(X.size(0))
        self.centroids = X[perm[:self.n_clusters]].clone()

        for i in range(self.max_iter):

            # Odległości
            distances = torch.cdist(X, self.centroids)

            # Przypisanie klastrów
            self.labels = torch.argmin(distances, dim=1)

            # Aktualizacja centroidów
            new_centroids = torch.stack([
                X[self.labels == k].mean(dim=0)
                if (self.labels == k).sum() > 0
                else self.centroids[k]
                for k in range(self.n_clusters)
            ])

            # Warunek stopu
            shift = torch.norm(new_centroids - self.centroids)
            if shift < self.tol:
                break

            self.centroids = new_centroids

        return self

# =========================
# 4. Grid Search (badania symulacyjne)
# =========================
k_values = range(2, 11)
results = []

print("\nRozpoczynam Grid Search...")

for k in k_values:
    sil_scores = []
    db_scores = []

    for seed in range(3):
        model = KMeansPyTorch(n_clusters=k, random_state=seed)
        model.fit(X_tensor)

        labels = model.labels.numpy()

        sil_scores.append(silhouette_score(X_scaled, labels))
        db_scores.append(davies_bouldin_score(X_scaled, labels))

    results.append({
        "k": k,
        "silhouette": np.mean(sil_scores),
        "davies_bouldin": np.mean(db_scores)
    })

    print(f"k={k} | Silhouette={np.mean(sil_scores):.4f} | DB={np.mean(db_scores):.4f}")

# Wybór najlepszego k
best_k = max(results, key=lambda x: x["silhouette"])["k"]
print(f"\nNajlepsze k (Silhouette): {best_k}")

# =========================
# 5. Wykresy metryk
# =========================
ks = [r["k"] for r in results]
sil_vals = [r["silhouette"] for r in results]
db_vals = [r["davies_bouldin"] for r in results]

plt.figure()
plt.plot(ks, sil_vals, marker='o')
plt.title("Silhouette Score vs liczba klastrów")
plt.xlabel("k")
plt.ylabel("Silhouette")
plt.grid()
plt.savefig("silhouette_plot.png")
plt.show()

plt.figure()
plt.plot(ks, db_vals, marker='o')
plt.title("Davies-Bouldin Score vs liczba klastrów")
plt.xlabel("k")
plt.ylabel("Davies-Bouldin")
plt.grid()
plt.savefig("db_plot.png")
plt.show()

# =========================
# 6. Model końcowy
# =========================
final_model = KMeansPyTorch(n_clusters=best_k)
final_model.fit(X_tensor)

labels = final_model.labels.numpy()
data["Cluster"] = labels

# =========================
# 7. Wizualizacja PCA
# =========================
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels)
plt.colorbar(scatter, label="Cluster")
plt.title(f"Segmentacja klientów (k={best_k})")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.savefig("pca_clusters.png")
plt.show()

# =========================
# 8. Interpretacja wyników
# =========================
print("\nLiczba klientów w klastrach:")
print(data["Cluster"].value_counts())

print("\nŚrednie wartości w klastrach:")
print(data.groupby("Cluster")[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].mean())

# =========================
# 9. Zapis wyników
# =========================
pd.DataFrame(results).to_csv("grid_search_results.csv", index=False)
data.to_csv("clustered_data.csv", index=False)

print("\nZakończono projekt.")