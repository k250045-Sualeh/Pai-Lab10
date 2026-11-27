from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target)

tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
y_pred = tree.predict(X_test)

def confusion(y_true, y_pred):
    TP = TN = FP = FN = 0
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            TP += 1
        elif t == 0 and p == 0:
            TN += 1
        elif t == 0 and p == 1:
            FP += 1
        else:
            FN += 1
    return TP, TN, FP, FN

def precision(y_true, y_pred):
    TP, TN, FP, FN = confusion(y_true, y_pred)
    return TP / (TP + FP)

def recall(y_true, y_pred):
    TP, TN, FP, FN = confusion(y_true, y_pred)
    return TP / (TP + FN)

def f1(y_true, y_pred):
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    return 2 * p * r / (p + r)

TP, TN, FP, FN = confusion(y_test, y_pred)
accuracy = (TP + TN) / (TP + TN + FP + FN)

print("TP =", TP, " TN =", TN, " FP =", FP, " FN =", FN)
print("Accuracy  :", round(accuracy, 4))
print("Precision :", round(precision(y_test, y_pred), 4))
print("Recall    :", round(recall(y_test, y_pred), 4))
print("F1-score  :", round(f1(y_test, y_pred), 4))

print("\nsklearn confusion matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nsklearn classification report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))

print(print("""Which metric is most important for cancer detection?
Recall is the most important metric here. A false negative means a patient who has cancer
is predicted as healthy, so they may not get treatment on time. A false positive only means
a healthy patient has to do an extra test, which is much less harmful. Therefore, we want a
high recall so the model misses as few cancer patients as possible."""))