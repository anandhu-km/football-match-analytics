import pandas as pd

# Load engineered dataset
data = pd.read_csv("data/processed/model_dataset.csv")

# Sort by date
data["Date"] = pd.to_datetime(data["Date"])
data = data.sort_values("Date").reset_index(drop=True)

# Separate features and target
X = data.drop(columns=["Date", "Target"])
y = data["Target"]

# Chronological 80/20 split
# Chronological split without separating matches on the same date
unique_dates = sorted(data["Date"].unique())

split_index = int(len(unique_dates) * 0.8)
split_date = unique_dates[split_index]

train_mask = data["Date"] < split_date
test_mask = data["Date"] >= split_date

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\nTraining ends:", data.loc[train_mask, "Date"].max())
print("Testing starts:", data.loc[test_mask, "Date"].min())



from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Identify categorical and numerical columns
categorical_features = ["HomeTeam", "AwayTeam"]

numerical_features = [
    "Home_AvgGoalsScored",
    "Home_AvgGoalsConceded",
    "Home_AvgPoints",
    "Away_AvgGoalsScored",
    "Away_AvgGoalsConceded",
    "Away_AvgPoints"
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("teams", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numbers", StandardScaler(), numerical_features)
    ]
)

# Create Logistic Regression model
logistic_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
logistic_model.fit(X_train, y_train)

print("\nLogistic Regression model trained successfully!")


from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Make predictions
y_pred = logistic_model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n--- Logistic Regression Evaluation ---")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Home Win", "Draw", "Away Win"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


from sklearn.ensemble import RandomForestClassifier

# Create Random Forest model
random_forest_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42
    ))
])

# Train model
random_forest_model.fit(X_train, y_train)

print("\nRandom Forest model trained successfully!")

# Make predictions
rf_predictions = random_forest_model.predict(X_test)

# Evaluate model
rf_accuracy = accuracy_score(y_test, rf_predictions)

print("\n--- Random Forest Evaluation ---")
print("Accuracy:", round(rf_accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    rf_predictions,
    target_names=["Home Win", "Draw", "Away Win"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_predictions))


import joblib
import os

# Create models folder if it doesn't exist
os.makedirs("models", exist_ok=True)

# Save Logistic Regression
joblib.dump(
    logistic_model,
    "models/logistic_regression.pkl"
)

# Save Random Forest
joblib.dump(
    random_forest_model,
    "models/random_forest.pkl"
)

print("\nBoth models saved successfully!")

# Create model comparison report

comparison = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Accuracy": [
        accuracy_score(y_test, y_pred),
        accuracy_score(y_test, rf_predictions)
    ]
})

comparison.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nModel comparison report saved!")
print(comparison)