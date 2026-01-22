import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Decision Tree without pruning
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

print("Accuracy without pruning:",
      accuracy_score(y_test, clf.predict(X_test)))

# Pre-pruned Decision Tree
pruned_clf = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=3,
    min_samples_split=5,
    random_state=42
)

pruned_clf.fit(X_train, y_train)

print("Accuracy with pre-pruning:",
    accuracy_score(y_test, pruned_clf.predict(X_test)))

# Visualization
plt.figure(figsize=(15, 8))
plot_tree(
    pruned_clf,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True
)
plt.show()

# Feature importance
print("\nFeature Importance:")
for f, i in zip(iris.feature_names, pruned_clf.feature_importances_):
    print(f, ":", i)
