"""Benchmark tabular fraud models on the organizer-listed claims dataset."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

TARGET = "FraudFound_P"
# Use claim and policy fields available near intake. Omit IDs, demographics
# and handling fields whose availability at intake is uncertain.
FEATURES = [
    "Month",
    "WeekOfMonth",
    "DayOfWeek",
    "Make",
    "AccidentArea",
    "DayOfWeekClaimed",
    "MonthClaimed",
    "WeekOfMonthClaimed",
    "Fault",
    "PolicyType",
    "VehicleCategory",
    "VehiclePrice",
    "Deductible",
    "Days_Policy_Accident",
    "Days_Policy_Claim",
    "PastNumberOfClaims",
    "AgeOfVehicle",
    "BasePolicy",
]
NUMERIC = {"WeekOfMonth", "WeekOfMonthClaimed", "Deductible"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/raw/fraud_oracle.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model", choices=("catboost", "boosting", "logistic"), default="catboost"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")

    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    data = pd.read_csv(args.csv)
    categorical = [column for column in FEATURES if column not in NUMERIC]
    data[categorical] = data[categorical].fillna("missing").astype(str)
    # Calendar splits keep the 1996 claims separate from training and threshold tuning.
    train, validation, test = (
        data.loc[data["Year"].eq(year)] for year in (1994, 1995, 1996)
    )
    for split in (train, validation, test):
        if set(split[TARGET]) != {0, 1}:
            raise ValueError("Each year must have both classes.")

    started = perf_counter()
    if args.model == "catboost":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier(
            iterations=700,
            depth=5,
            learning_rate=0.05,
            eval_metric="PRAUC",
            random_seed=42,
            thread_count=4,
            allow_writing_files=False,
        )
        model.fit(
            train[FEATURES],
            train[TARGET],
            cat_features=categorical,
            eval_set=(validation[FEATURES], validation[TARGET]),
            early_stopping_rounds=50,
            verbose=50,
        )
    else:
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

        numeric = [column for column in FEATURES if column in NUMERIC]
        if args.model == "boosting":
            preprocess = ColumnTransformer(
                [
                    (
                        "categorical",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value", unknown_value=-1
                        ),
                        categorical,
                    ),
                    ("numeric", "passthrough", numeric),
                ]
            )
            classifier = HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=15,
                categorical_features=list(range(len(categorical))),
                early_stopping=False,
                random_state=42,
            )
        else:
            preprocess = ColumnTransformer(
                [
                    (
                        "categorical",
                        OneHotEncoder(handle_unknown="ignore"),
                        categorical,
                    ),
                    (
                        "numeric",
                        make_pipeline(
                            SimpleImputer(strategy="median"), StandardScaler()
                        ),
                        numeric,
                    ),
                ]
            )
            classifier = LogisticRegression(max_iter=500)
        model = make_pipeline(preprocess, classifier)
        model.fit(train[FEATURES], train[TARGET])
    fit_seconds = perf_counter() - started
    validation_scores = model.predict_proba(validation[FEATURES])[:, 1]
    precision, recall, thresholds = precision_recall_curve(
        validation[TARGET], validation_scores
    )
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    threshold = float(thresholds[np.argmax(f1)])

    scores = model.predict_proba(test[FEATURES])[:, 1]
    predicted = scores >= threshold
    labels = test[TARGET]
    report = {
        "model": (
            model.__class__.__name__
            if args.model == "catboost"
            else classifier.__class__.__name__
        ),
        "scope": "Standalone historical tabular benchmark. VeriClaim intake lacks compatible features.",
        "library_version": version(
            "catboost" if args.model == "catboost" else "scikit-learn"
        ),
        "split": {
            str(year): {"rows": len(frame), "positive_labels": int(frame[TARGET].sum())}
            for year, frame in zip((1994, 1995, 1996), (train, validation, test))
        },
        "features": FEATURES,
        "training_seconds": round(fit_seconds, 2),
        "threshold": threshold,
        "threshold_selection": "Maximum F1 on 1995 validation data",
        "test_average_precision": float(average_precision_score(labels, scores)),
        "test_positive_rate_baseline": float(labels.mean()),
        "test_roc_auc": float(roc_auc_score(labels, scores)),
        "test_precision": float(precision_score(labels, predicted, zero_division=0)),
        "test_recall": float(recall_score(labels, predicted, zero_division=0)),
        "test_f1": float(f1_score(labels, predicted, zero_division=0)),
        "test_confusion_matrix_tn_fp_fn_tp": confusion_matrix(labels, predicted)
        .ravel()
        .tolist(),
        "test_review_rate": float(predicted.mean()),
    }
    args.output.mkdir(parents=True)
    if args.model == "catboost":
        report["trees"] = model.tree_count_
        report["feature_importance"] = dict(
            sorted(
                zip(FEATURES, model.get_feature_importance().tolist()),
                key=lambda item: -item[1],
            )
        )
        model.save_model(str(args.output / "fraud.cbm"))
    else:
        joblib.dump(model, args.output / "fraud.joblib")
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
