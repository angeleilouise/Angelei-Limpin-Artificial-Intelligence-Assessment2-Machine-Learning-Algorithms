# Penguin Sex Classification Using Decision Tree and K-Nearest Neighbors

# ------------------------------------------------------------
# 1. Import libraries
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import machine learning tools
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

# Import preprocessing tools
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Import evaluation tools
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from pathlib import Path

print("All libraries imported successfully!")


# ------------------------------------------------------------
# 2. Load the penguin dataset
# ------------------------------------------------------------

# Keep palmerpenguins_extended.csv in the same folder as this Python file.
# If your CSV is stored somewhere else, change the path below.
DATA_PATH = Path(__file__).parent / "palmerpenguins_extended.csv"

df = pd.read_csv(DATA_PATH)

print("\nFirst five rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nSex distribution:")
print(df["sex"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())


# ------------------------------------------------------------
# 3. Visualize the distribution of penguin sex
# ------------------------------------------------------------

sns.countplot(data=df, x="sex")
plt.title("Distribution of Penguin Sex")
plt.xlabel("Penguin Sex")
plt.ylabel("Number of Penguins")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 4. Select features and target variable
# ------------------------------------------------------------

# Use four physical measurements as input features.
X = df[
    [
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g"
    ]
]

# Predict whether each penguin is female or male.
y = df["sex"]

print("\nSelected features:")
print(X.head())

print("\nTarget variable:")
print(y.head())


# ------------------------------------------------------------
# 5. Split the data into training and testing sets
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data:", len(X_train))
print("Testing data:", len(X_test))


# ------------------------------------------------------------
# 6. Set up five-fold stratified cross-validation
# ------------------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\n5-Fold Cross-Validation Ready!")


# ------------------------------------------------------------
# 7. Train the original (untuned) models for comparison
# ------------------------------------------------------------

# Original Decision Tree model
original_dt_model = DecisionTreeClassifier(random_state=42)
original_dt_model.fit(X_train, y_train)
original_dt_predictions = original_dt_model.predict(X_test)
original_dt_accuracy = accuracy_score(y_test, original_dt_predictions)

# Original KNN model.
# Scaling is included because KNN uses distances to find neighbors.
original_knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])

original_knn_pipeline.fit(X_train, y_train)
original_knn_predictions = original_knn_pipeline.predict(X_test)
original_knn_accuracy = accuracy_score(y_test, original_knn_predictions)

print("\nOriginal Decision Tree Test Accuracy:")
print(f"{original_dt_accuracy * 100:.2f}%")

print("\nOriginal KNN Test Accuracy:")
print(f"{original_knn_accuracy * 100:.2f}%")


# ------------------------------------------------------------
# 8. Tune the Decision Tree model using GridSearchCV
# ------------------------------------------------------------

dt_model = DecisionTreeClassifier(random_state=42)

dt_parameters = {
    "max_depth": [None, 3, 5, 7, 10, 15],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "criterion": ["gini", "entropy"]
}

dt_search = GridSearchCV(
    estimator=dt_model,
    param_grid=dt_parameters,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

dt_search.fit(X_train, y_train)

best_dt_model = dt_search.best_estimator_

print("\nBest Decision Tree Parameters:")
print(dt_search.best_params_)

print("\nBest Decision Tree Cross-Validation Accuracy:")
print(f"{dt_search.best_score_ * 100:.2f}%")


# ------------------------------------------------------------
# 9. Evaluate the tuned Decision Tree model
# ------------------------------------------------------------

dt_predictions = best_dt_model.predict(X_test)
dt_accuracy = accuracy_score(y_test, dt_predictions)

print("\nTuned Decision Tree Test Accuracy:")
print(f"{dt_accuracy * 100:.2f}%")


# ------------------------------------------------------------
# 10. Tune the KNN model using GridSearchCV
# ------------------------------------------------------------

# The scaler is inside the pipeline so it is fitted separately
# within each cross-validation training fold.
knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])

knn_parameters = {
    "knn__n_neighbors": [3, 5, 7, 9, 11, 13, 15],
    "knn__weights": ["uniform", "distance"],
    "knn__p": [1, 2]
}

knn_search = GridSearchCV(
    estimator=knn_pipeline,
    param_grid=knn_parameters,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

knn_search.fit(X_train, y_train)

best_knn_model = knn_search.best_estimator_

print("\nBest KNN Parameters:")
print(knn_search.best_params_)

print("\nBest KNN Cross-Validation Accuracy:")
print(f"{knn_search.best_score_ * 100:.2f}%")


# ------------------------------------------------------------
# 11. Evaluate the tuned KNN model
# ------------------------------------------------------------

knn_predictions = best_knn_model.predict(X_test)
knn_accuracy = accuracy_score(y_test, knn_predictions)

print("\nTuned KNN Test Accuracy:")
print(f"{knn_accuracy * 100:.2f}%")


# ------------------------------------------------------------
# 12. Calculate the average testing accuracy
# ------------------------------------------------------------

accuracies = np.array([dt_accuracy, knn_accuracy])
average_accuracy = np.mean(accuracies)

print("\nDecision Tree Test Accuracy:", f"{dt_accuracy * 100:.2f}%")
print("KNN Test Accuracy:", f"{knn_accuracy * 100:.2f}%")
print("Average Testing Accuracy:", f"{average_accuracy * 100:.2f}%")


# ------------------------------------------------------------
# 13. Display classification reports
# ------------------------------------------------------------

print("\nDECISION TREE RESULTS")
print(classification_report(y_test, dt_predictions))

print("\nKNN RESULTS")
print(classification_report(y_test, knn_predictions))


# ------------------------------------------------------------
# 14. Display the Decision Tree confusion matrix
# ------------------------------------------------------------

class_labels = ["female", "male"]

dt_cm = confusion_matrix(
    y_test,
    dt_predictions,
    labels=class_labels
)

sns.heatmap(
    dt_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_labels,
    yticklabels=class_labels
)

plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 15. Display the KNN confusion matrix
# ------------------------------------------------------------

knn_cm = confusion_matrix(
    y_test,
    knn_predictions,
    labels=class_labels
)

sns.heatmap(
    knn_cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=class_labels,
    yticklabels=class_labels
)

plt.title("KNN Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 16. Compare the final testing accuracy of both models
# ------------------------------------------------------------

models = ["Decision Tree", "KNN"]
model_accuracies = [
    dt_accuracy * 100,
    knn_accuracy * 100
]

plt.figure(figsize=(7, 5))
bars = plt.bar(models, model_accuracies)

plt.title("Comparison of Model Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

for bar, accuracy in zip(bars, model_accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        accuracy + 1,
        f"{accuracy:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 17. Display the final experiment summary
# ------------------------------------------------------------

results = pd.DataFrame({
    "Model": ["Decision Tree", "KNN"],
    "Cross-Validation Accuracy (%)": [
        dt_search.best_score_ * 100,
        knn_search.best_score_ * 100
    ],
    "Test Accuracy (%)": [
        dt_accuracy * 100,
        knn_accuracy * 100
    ]
})

print("\nFINAL EXPERIMENT SUMMARY")
print(results.round(2).to_string(index=False))

if dt_accuracy > knn_accuracy:
    print("\nDecision Tree performed better on the test data.")
elif knn_accuracy > dt_accuracy:
    print("\nKNN performed better on the test data.")
else:
    print("\nBoth models achieved the same test accuracy.")


# ------------------------------------------------------------
# 18. Compare original and tuned Decision Tree accuracy
# ------------------------------------------------------------

dt_comparison = pd.DataFrame({
    "Result": [
        "Original Decision Tree Testing Accuracy",
        "Tuned Decision Tree Cross-Validation Accuracy",
        "Tuned Decision Tree Testing Accuracy"
    ],
    "Accuracy (%)": [
        original_dt_accuracy * 100,
        dt_search.best_score_ * 100,
        dt_accuracy * 100
    ]
})

print("\nDECISION TREE ACCURACY COMPARISON")
print(dt_comparison.round(2).to_string(index=False))


# ------------------------------------------------------------
# 19. Display evaluation metrics and descriptions
# ------------------------------------------------------------

evaluation_metrics = pd.DataFrame({
    "Evaluation Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "Confusion Matrix"
    ],
    "Description": [
        "Measures the proportion of correct predictions.",
        "Measures how many predicted class cases were correct.",
        "Measures how many actual class cases were correctly identified.",
        "Combines precision and recall into one score.",
        "Displays correct and incorrect predictions for each class."
    ]
})

print("\nEVALUATION METRICS")
print(evaluation_metrics.to_string(index=False))


# ------------------------------------------------------------
# 20. Display the best hyperparameters
# ------------------------------------------------------------

dt_best = dt_search.best_params_
knn_best = knn_search.best_params_

hyperparameter_table = pd.DataFrame({
    "Hyperparameter": [
        "Criterion",
        "Max. Depth",
        "Min. Samples per Leaf",
        "Min. Samples to Split",
        "Number of Neighbors",
        "Distance (p)",
        "Weights",
        "Best CV Accuracy"
    ],
    "Decision Tree": [
        dt_best["criterion"],
        dt_best["max_depth"],
        dt_best["min_samples_leaf"],
        dt_best["min_samples_split"],
        "N/A",
        "N/A",
        "N/A",
        f"{dt_search.best_score_ * 100:.2f}%"
    ],
    "KNN": [
        "N/A",
        "N/A",
        "N/A",
        "N/A",
        knn_best["knn__n_neighbors"],
        knn_best["knn__p"],
        knn_best["knn__weights"],
        f"{knn_search.best_score_ * 100:.2f}%"
    ]
})

print("\nBEST HYPERPARAMETERS")
print(hyperparameter_table.to_string(index=False))


# ------------------------------------------------------------
# 21. Compare original and tuned KNN accuracy
# ------------------------------------------------------------

knn_comparison = pd.DataFrame({
    "Result": [
        "Original KNN Testing Accuracy",
        "Tuned KNN Cross-Validation Accuracy",
        "Tuned KNN Testing Accuracy"
    ],
    "Accuracy (%)": [
        original_knn_accuracy * 100,
        knn_search.best_score_ * 100,
        knn_accuracy * 100
    ]
})

print("\nKNN ACCURACY COMPARISON")
print(knn_comparison.round(2).to_string(index=False))

print("\nExperiment completed successfully!")