import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

digits = load_digits()
X, y = digits.data, digits.target
print("Original shape:", X.shape)

X_scaled = StandardScaler().fit_transform(X)

pca2 = PCA(n_components=2)
X_2d = pca2.fit_transform(X_scaled)
print("Variance kept by 2 components:", round(pca2.explained_variance_ratio_.sum(), 3))

plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap="tab10", s=10)
plt.colorbar(scatter, label="Digit")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Digits Dataset after PCA (2 components)")
plt.show()

pca_full = PCA().fit(X_scaled)
cumulative = np.cumsum(pca_full.explained_variance_ratio_)
n_95 = np.argmax(cumulative >= 0.95) + 1
print("Components needed for 95% variance:", n_95)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y)

knn_full = KNeighborsClassifier(n_neighbors=5)
t0 = time.time()
knn_full.fit(X_train, y_train)
train_time_full = time.time() - t0
t0 = time.time()
acc_full = knn_full.score(X_test, y_test)
pred_time_full = time.time() - t0

pca95 = PCA(n_components=0.95)
X_train_pca = pca95.fit_transform(X_train)
X_test_pca = pca95.transform(X_test)
print("Reduced shape (95% variance):", X_train_pca.shape)

knn_pca = KNeighborsClassifier(n_neighbors=5)
t0 = time.time()
knn_pca.fit(X_train_pca, y_train)
train_time_pca = time.time() - t0
t0 = time.time()
acc_pca = knn_pca.score(X_test_pca, y_test)
pred_time_pca = time.time() - t0

print("\n----------------------------------------------------------------")
print(f"{'Model':<22}{'Features':>9}{'Accuracy':>10}{'Train(s)':>11}{'Predict(s)':>12}")
print("----------------------------------------------------------------")
print(f"{'KNN (original)':<22}{X_train.shape[1]:>9}{acc_full:>10.4f}{train_time_full:>11.5f}{pred_time_full:>12.5f}")
print(f"{'KNN (PCA 95%)':<22}{X_train_pca.shape[1]:>9}{acc_pca:>10.4f}{train_time_pca:>11.5f}{pred_time_pca:>12.5f}")
print("----------------------------------------------------------------")

print("""Observation:
PCA reduced the digits data from 64 features to about 40, so the model uses almost 40% fewer
features. The accuracy stayed nearly the same, around 97% for both KNN models. The prediction
time was a little lower with PCA because KNN has fewer distances to calculate for each point.
The difference is very small here since the dataset is small, but it would matter much more on
a large dataset. Overall, PCA gave a lighter and slightly faster model without losing much accuracy.""")