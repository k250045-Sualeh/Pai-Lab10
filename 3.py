import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

X, _ = make_blobs(n_samples=200,
                  centers=[[25, 20], [25, 80], [55, 50], [85, 20], [85, 80]],
                  cluster_std=6, random_state=3)

inertias = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertias.append(km.inertia_)
    print("k =", k, " inertia =", round(km.inertia_, 1))

plt.plot(range(1, 11), inertias, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia (WCSS)")
plt.title("Elbow Method")
plt.xticks(range(1, 11))
plt.grid(True)
plt.show()

best_k = 5
print("\nChosen k =", best_k)

kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=42)
labels = kmeans.fit_predict(X)
centers = kmeans.cluster_centers_

plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=25)
plt.scatter(centers[:, 0], centers[:, 1], c="red", marker="X", s=200, label="Centroids")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Clusters (k = 5)")
plt.legend()
plt.show()

print("\nCluster  Customers  Centroid (income, spending)")
for i in range(best_k):
    count = np.sum(labels == i)
    print(f"{i:^7}  {count:^9}  ({centers[i][0]:.1f}, {centers[i][1]:.1f})")

def name_cluster(income, spending):
    if income < 40:
        inc = "Low income"
    elif income < 70:
        inc = "Medium income"
    else:
        inc = "High income"
    if spending < 35:
        spend = "low spending"
    elif spending < 65:
        spend = "medium spending"
    else:
        spend = "high spending"
    return inc + ", " + spend

print("\nBusiness names:")
for i in range(best_k):
    print("Cluster", i, "->", name_cluster(centers[i][0], centers[i][1]))