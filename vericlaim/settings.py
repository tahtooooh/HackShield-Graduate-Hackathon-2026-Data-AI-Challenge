"""Paths and thresholds shared by the command-line runner and claim pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_DATA_DIR = PROJECT_ROOT / "data" / "synthetic-dataset"

DEFAULT_CLAIMS_PATH = SYNTHETIC_DATA_DIR / "claims.json"
DEFAULT_POLICIES_PATH = SYNTHETIC_DATA_DIR / "policies.json"
DEFAULT_CONTRACT_PATH = SYNTHETIC_DATA_DIR / "contracts" / "auto-policy-synthetic.md"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
PHOTO_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
DAMAGE_LABELS = {
    "be_den": ("Broken light", "#ef4444"),
    "mat_bo_phan": ("Missing part", "#f97316"),
    "mop_lom": ("Dent", "#eab308"),
    "rach": ("Tear", "#a855f7"),
    "thung": ("Puncture", "#ec4899"),
    "tray_son": ("Paint scratch", "#22c55e"),
    "vo_kinh": ("Broken glass", "#38bdf8"),
}

# This is a routing threshold for the baseline rules, not a fraud probability.
FRAUD_REVIEW_THRESHOLD = 0.4
