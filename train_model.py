
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# File paths
DATA_FILE = Path("data/emails.csv")
MODEL_DIR = Path("models")
MODEL_FILE = MODEL_DIR / "spam_model.pkl"

# 1. Load the dataset
if not DATA_FILE.exists():
    raise FileNotFoundError(
        "data/emails.csv not found. Run prepare_dataset.py first."
    )

df = pd.read_csv(DATA_FILE)
df = df.dropna(subset=["text", "label"])

df["text"] = df["text"].astype(str)
df["label"] = df["label"].astype(str).str.strip().str.lower()

# Keep only the two expected labels
df = df[df["label"].isin(["spam", "ham"])]

if df["label"].nunique() != 2:
    raise ValueError("Dataset must contain both spam and ham emails.")

print("Dataset loaded successfully!")
print("Total emails:", len(df))
print("\nClass distribution:")
print(df["label"].value_counts())

# 2. Separate features and labels
X = df["text"]
y = df["label"]

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining emails:", len(X_train))
print("Testing emails:", len(X_test))

# 4. Build the ML pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            max_features=20000
        )
    ),
    ("classifier", MultinomialNB())
])

# 5. Train the model
print("\nTraining the spam detection model...")
model.fit(X_train, y_train)

# 6. Predict labels for unseen test emails
y_pred = model.predict(X_test)

# 7. Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL RESULTS ==========")
print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=["ham", "spam"],
    zero_division=0
))

print("Confusion Matrix (rows=true, columns=predicted):")
print(confusion_matrix(
    y_test,
    y_pred,
    labels=["ham", "spam"]
))

# 8. Save the trained model
MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_FILE)

print("\nModel saved successfully!")
print("Model location:", MODEL_FILE)
