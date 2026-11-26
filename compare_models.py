
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "data" / "emails.csv"

df = pd.read_csv(DATA_FILE)
X = df["text"].fillna("")
y = df["label"]

# Use the same split for both models
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Define the algorithms
models = {
    "Multinomial Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            max_features=20000
        )),
        ("classifier", MultinomialNB())
    ]),

    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            max_features=20000
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])
}

# Train and evaluate each model
results = []

for name, model in models.items():
    print(f"\nTraining: {name}")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    results.append({
        "Model": name,
        "Accuracy (%)": round(accuracy * 100, 2)
    })

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

# Display comparison
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Save results
output_file = BASE_DIR / "model_comparison.csv"
results_df.to_csv(output_file, index=False)

print(f"\nComparison saved to: {output_file}")
