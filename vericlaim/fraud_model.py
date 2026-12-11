"""Score complete benchmark-format profiles with a trusted local fraud model."""

import json
import math
from pathlib import Path

from vericlaim.fraud_features import FEATURES, NUMERIC


PROFILE_FIELDS = {
    "Month": ("Incident month", "Nov"),
    "WeekOfMonth": ("Incident week of month", 3),
    "DayOfWeek": ("Incident weekday", "Monday"),
    "Make": ("Vehicle make", "Honda"),
    "AccidentArea": ("Incident area", "Urban"),
    "DayOfWeekClaimed": ("Report weekday", "Tuesday"),
    "MonthClaimed": ("Report month", "Nov"),
    "WeekOfMonthClaimed": ("Report week of month", 3),
    "Fault": ("Reported fault", "Third Party"),
    "PolicyType": ("Policy type", "Sedan - Collision"),
    "VehicleCategory": ("Vehicle category", "Sedan"),
    "VehiclePrice": ("Vehicle price band", "20000 to 29000"),
    "Deductible": ("Benchmark deductible", 300),
    "Days_Policy_Accident": ("Policy age at incident", "more than 30"),
    "Days_Policy_Claim": ("Policy age at report", "more than 30"),
    "PastNumberOfClaims": ("Past claims", "none"),
    "AgeOfVehicle": ("Vehicle age", "5 years"),
    "BasePolicy": ("Base coverage", "Collision"),
}
NUMERIC_OPTIONS = {
    "WeekOfMonth": list(range(1, 6)),
    "WeekOfMonthClaimed": list(range(1, 6)),
    "Deductible": [300, 400, 500, 700],
}


class FraudModel:
    """Use the saved preprocessing and review threshold from historical evaluation."""

    def __init__(self, checkpoint: Path) -> None:
        metadata_path = checkpoint.with_suffix(".json")
        if not metadata_path.is_file():
            metadata_path = checkpoint.with_name("metrics.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.native_categories = checkpoint.suffix.lower() == ".cbm"
        if self.native_categories:
            from catboost import CatBoostClassifier

            self.model = CatBoostClassifier()
            self.model.load_model(str(checkpoint))
            feature_names = list(self.model.feature_names_)
            categories = metadata["categories"].items()
        else:
            import joblib

            self.model = joblib.load(checkpoint)
            feature_names = list(self.model.feature_names_in_)
            encoder = self.model.named_steps["columntransformer"].named_transformers_["categorical"]
            categories = zip((name for name in FEATURES if name not in NUMERIC), encoder.categories_, strict=True)
        self.name = metadata["model"]
        self.threshold = float(metadata["threshold"])
        self.training_rows = metadata.get("training_rows", metadata.get("split", {}).get("1994", {}).get("rows"))
        if metadata["features"] != FEATURES or feature_names != FEATURES:
            raise ValueError("The fraud checkpoint uses an incompatible set of inputs.")
        if not 0 <= self.threshold <= 1 or list(self.model.classes_) != [0, 1]:
            raise ValueError("The fraud checkpoint has an invalid review threshold or class order.")

        self.options = {name: [str(value) for value in values] for name, values in categories}
        self.options.update(NUMERIC_OPTIONS)
        if self.options.keys() != set(FEATURES):
            raise ValueError("The fraud checkpoint has incomplete profile options.")

    def describe(self) -> dict:
        """Supply the supported options and an explicitly synthetic demo profile."""
        return {
            "name": self.name,
            "fields": [
                {"name": name, "label": PROFILE_FIELDS[name][0], "options": self.options[name]}
                for name in FEATURES
            ],
            "example": {name: PROFILE_FIELDS[name][1] for name in FEATURES},
        }

    def validate(self, profile: object) -> dict:
        """Validate the complete profile without making up missing claim information."""
        if not isinstance(profile, dict) or profile.keys() != self.options.keys():
            raise ValueError("The fraud test requires a complete benchmark profile.")
        normalized = {}
        for name in FEATURES:
            value = profile[name]
            options = self.options[name]
            # Browser select inputs return strings, including for numeric features.
            selected = next((option for option in options if str(option) == str(value)), None)
            if selected is None:
                raise ValueError(f"Choose a supported value for {PROFILE_FIELDS[name][0]}.")
            normalized[name] = selected
        return normalized

    def score(self, profile: dict) -> dict:
        """Compute the historical classifier score for validated inputs."""
        import pandas as pd

        inputs = pd.DataFrame([profile], columns=FEATURES)
        options = {"thread_count": 1} if self.native_categories else {}
        score = float(self.model.predict_proba(inputs, **options)[0, 1])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("The fraud model returned an invalid score.")
        return {
            "model": self.name,
            "score": score,
            "threshold": self.threshold,
            "flagged": score >= self.threshold,
            "profile": profile,
            "training_rows": self.training_rows,
        }
