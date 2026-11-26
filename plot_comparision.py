
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).parent
CSV_FILE = BASE_DIR / "model_comparison.csv"
OUTPUT_FILE = BASE_DIR / "model_comparison.png"

# Load saved comparison results
df = pd.read_csv(CSV_FILE)

# Create the comparison chart
plt.figure(figsize=(8, 5))
plt.bar(df["Model"], df["Accuracy (%)"])

plt.title("Spam Email Detection: Model Accuracy Comparison")
plt.xlabel("Machine Learning Model")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=10)
plt.tight_layout()

# Save the chart
plt.savefig(OUTPUT_FILE, dpi=300)
plt.show()

print(f"Chart saved to: {OUTPUT_FILE}")
