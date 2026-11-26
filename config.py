"""Central configuration for AURORA-Mail (paths, seeds, split sizes)."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
AURORA_DATA_DIR = DATA_DIR / "aurora"
UNIFIED_CSV = AURORA_DATA_DIR / "unified_emails.csv"
MODEL_DIR = BASE_DIR / "models" / "aurora"
RESULTS_DIR = BASE_DIR / "results" / "aurora"

SEED = 42

# Train / calibration / test fractions. The calibration split is used ONLY to
# fit probability calibrators, fusion weights and fusion thresholds. The test
# split is never used for any fitting or tuning step.
SPLIT_FRACTIONS = (0.60, 0.20, 0.20)

# Text is truncated before vectorisation to bound memory/time on huge emails.
MAX_BODY_CHARS_STORED = 50_000
MAX_TEXT_CHARS_WORD = 20_000
MAX_TEXT_CHARS_CHAR = 6_000

LABELS = ("ham", "spam")
