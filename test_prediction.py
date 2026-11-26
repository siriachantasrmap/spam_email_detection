
from pathlib import Path
import joblib

MODEL_FILE = Path(__file__).parent / "models" / "spam_model_lr.pkl"

model = joblib.load(MODEL_FILE)

subject = "You won a free prize!"
body = (
    "Congratulations! You have won a free prize. "
    "Click here now to claim your reward. Limited time offer!"
)

email_text = f"{subject}\n{body}"

prediction = model.predict([email_text])[0]
probabilities = model.predict_proba([email_text])[0]

print("Model: TF-IDF + Logistic Regression")
print("Prediction:", prediction)
print("\nClass probabilities:")

for label, probability in zip(model.classes_, probabilities):
    print(f"{label}: {probability * 100:.2f}%")
