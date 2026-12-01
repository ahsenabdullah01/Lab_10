
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# 1. Load dataset
df = pd.read_csv("bank.csv", sep=";")

# 2. Select numerical and categorical features
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 3. First split: 60% training and 40% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

# 4. Second split: 20% validation and 20% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Dataset rows:", len(df))
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

# 5. Preprocessing
def create_preprocessing():
    return ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

# 6. Define six candidate models
candidates = [
    ("KNN", 3, KNeighborsClassifier(n_neighbors=3)),
    ("KNN", 5, KNeighborsClassifier(n_neighbors=5)),
    ("KNN", 9, KNeighborsClassifier(n_neighbors=9)),
    ("Decision Tree", 3, DecisionTreeClassifier(max_depth=3, random_state=42)),
    ("Decision Tree", 5, DecisionTreeClassifier(max_depth=5, random_state=42)),
    ("Decision Tree", 8, DecisionTreeClassifier(max_depth=8, random_state=42))
]

best_model = None
best_f1 = -1
best_name = ""
best_setting = None

print("\nValidation F1 Scores")
print("Classifier | Setting | Validation F1")

# 7. Train and evaluate all six candidates
for name, setting, classifier in candidates:

    model = Pipeline([
        ("prepare", create_preprocessing()),
        ("model", classifier)
    ])

    model.fit(X_train, y_train)

    val_predictions = model.predict(X_val)

    score = f1_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    print(f"{name} | {setting} | {score:.3f}")

    # Select the model with the highest validation F1
    if score > best_f1:
        best_f1 = score
        best_model = model
        best_name = name
        best_setting = setting

# 8. Display selected classifier
print("\nSelected Classifier:", best_name)
print("Selected Setting:", best_setting)
print("Best Validation F1:", round(best_f1, 3))

# 9. Evaluate selected model on untouched test data
test_predictions = best_model.predict(X_test)
test_probability = best_model.predict_proba(X_test)[:, 1]

print("\nFinal Test Results")
print("Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("Precision:", round(
    precision_score(y_test, test_predictions, zero_division=0), 3
))

print("Recall:", round(
    recall_score(y_test, test_predictions, zero_division=0), 3
))

print("F1-score:", round(
    f1_score(y_test, test_predictions, zero_division=0), 3
))

print("ROC-AUC:", round(
    roc_auc_score(y_test, test_probability), 3
))

# 10. Conclusion
print("\nConclusion:")
print(
    "False negatives are customers who actually subscribed "
    "but were predicted as not subscribed."
)

print(
    "Recall measures how many actual subscribers were identified. "
    "Higher recall means fewer false negatives."
)
