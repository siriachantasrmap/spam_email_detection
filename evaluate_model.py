
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "data" / "emails.csv"
MODEL_FILE = BASE_DIR / "models" / "spam_model.pkl"

# Load dataset and trained model
df = pd.read_csv(DATA_FILE)
model = joblib.load(MODEL_FILE)

X = df["text"].fillna("")
y = df["label"]

# Recreate the same test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Predict email categories
y_pred = model.predict(X_test)

# Display evaluation results
print("Model Evaluation Results")
print("-" * 40)
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Plot confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=["ham", "spam"],
    display_labels=["Legitimate", "Spam"],
    cmap="Blues"
)

plt.title("Spam Email Detection - Confusion Matrix")
plt.tight_layout()

# Save graph for the project report
output_file = BASE_DIR / "confusion_matrix.png"
plt.savefig(output_file, dpi=300)
plt.show()

print(f"\nConfusion matrix saved to: {output_file}")
