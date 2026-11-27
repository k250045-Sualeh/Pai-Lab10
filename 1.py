import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

wine = load_wine()
X, y = wine.data, wine.target
print("Samples  :", X.shape[0])
print("Features :", X.shape[1])
print("Classes  :", len(wine.target_names), wine.target_names)
print("Feature names:")
for name in wine.feature_names:
    print("  -", name)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
tree = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
forest = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)

print("\n-------------------------------")
print(f"{'Model':<20}{'Accuracy':>10}")
print("-------------------------------")
print(f"{'KNN (k=5)':<20}{knn.score(X_test, y_test):>10.4f}")
print(f"{'Decision Tree':<20}{tree.score(X_test, y_test):>10.4f}")
print(f"{'Random Forest':<20}{forest.score(X_test, y_test):>10.4f}")
print("-------------------------------")

k_values = list(range(1, 21))
accuracies = []
for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    accuracies.append(model.score(X_test, y_test))

best_acc = max(accuracies)
best_k = k_values[accuracies.index(best_acc)]
print("\nBest k =", best_k, "with accuracy =", round(best_acc, 4))

plt.plot(k_values, accuracies, marker="o")
plt.xlabel("k (number of neighbors)")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy vs k (Wine dataset)")
plt.xticks(k_values)
plt.grid(True)
plt.show()