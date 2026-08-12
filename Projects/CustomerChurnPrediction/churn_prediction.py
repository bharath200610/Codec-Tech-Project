import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("Loading dataset...")

# Load dataset
df = pd.read_csv("customer_churn.csv")

# Remove customer ID
if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Fill missing values
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Convert target column
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Convert all categorical columns
df = pd.get_dummies(
    df,
    drop_first=True
)
print(df.columns)
print(df.head())
# Features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training model...")

# Train model
model = LogisticRegression(
    max_iter=5000
)

model.fit(
    X_train,
    y_train
)

# Predictions
predictions = model.predict(
    X_test
)

# Metrics
accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions
)

recall = recall_score(
    y_test,
    predictions
)

f1 = f1_score(
    y_test,
    predictions
)

print("\n===== MODEL PERFORMANCE =====")

print(f"Accuracy  : {accuracy*100:.2f}%")
print(f"Precision : {precision*100:.2f}%")
print(f"Recall    : {recall*100:.2f}%")
print(f"F1 Score  : {f1*100:.2f}%")

print("=============================")

# Test prediction
sample_customer = X.iloc[[0]]

prediction = model.predict(
    sample_customer
)[0]

probability = model.predict_proba(
    sample_customer
)[0][1]

print("\n===== SAMPLE CUSTOMER =====")

if prediction == 1:
    print("Prediction: CUSTOMER WILL LEAVE")
else:
    print("Prediction: CUSTOMER WILL STAY")

print(
    f"Churn Probability: {probability:.2%}"
)