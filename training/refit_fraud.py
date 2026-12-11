"""Expand the fraud training window and select models by temporal validation."""

import argparse
import json
from pathlib import Path

from training.train_fraud import FEATURES, NUMERIC, TARGET


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/raw/fraud_oracle.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--xgboost-device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")

    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
    from sklearn.metrics import precision_recall_curve, precision_score, recall_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

    data = pd.read_csv(args.csv)
    categories = [field for field in FEATURES if field not in NUMERIC]
    numeric = [field for field in FEATURES if field in NUMERIC]
    data[categories] = data[categories].fillna("missing").astype(str)
    first_half = {"Jan", "Feb", "Mar", "Apr", "May", "Jun"}
    early_1995 = data["Year"].eq(1995) & data["Month"].isin(first_half)
    late_1995 = data["Year"].eq(1995) & ~data["Month"].isin(first_half)
    train = data.loc[data["Year"].eq(1994) | early_1995]
    validation = data.loc[late_1995]
    if any(set(split[TARGET]) != {0, 1} for split in (train, validation)):
        raise ValueError("The training and validation windows must contain both labels.")

    candidates = []
    histogram_settings = [
        # Each tuple sets iterations, leaf count, minimum leaf size, and L2 regularization.
        (50, 7, 35, 5), (100, 7, 35, 5), (160, 7, 50, 8),
        (60, 12, 25, 4), (120, 12, 35, 6), (200, 12, 40, 10),
        (75, 18, 35, 4), (150, 18, 45, 8),
    ]
    for iterations, leaves, minimum, l2 in histogram_settings:
        preprocess = ColumnTransformer([
            ("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categories),
            ("numeric", "passthrough", numeric),
        ])
        model = HistGradientBoostingClassifier(
            max_iter=iterations, max_leaf_nodes=leaves, min_samples_leaf=minimum,
            l2_regularization=l2, learning_rate=0.06, early_stopping=False, random_state=42,
            categorical_features=list(range(len(categories))),
        )
        candidates.append((make_pipeline(preprocess, model), "CPU"))

    if args.xgboost_device:
        from xgboost import XGBClassifier
        from xgboost.core import XGBoostError

        for trees, depth, child_weight in ((60, 2, 5), (120, 3, 5), (180, 3, 8), (120, 4, 8), (240, 4, 10)):
            preprocess = ColumnTransformer([
                ("categorical", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), categories),
                ("numeric", "passthrough", numeric),
            ])
            model = XGBClassifier(
                tree_method="hist", device=args.xgboost_device, max_bin=64, n_jobs=2,
                n_estimators=trees, max_depth=depth, min_child_weight=child_weight,
                learning_rate=0.06, subsample=0.9, colsample_bytree=0.9, reg_lambda=6, random_state=42,
            )
            candidates.append((make_pipeline(preprocess, model), args.xgboost_device))

    runs = []
    winner = None
    best_ap = -1.0
    for index, (candidate, requested_device) in enumerate(candidates, start=1):
        estimator = candidate.steps[-1][1]
        device = "CPU"
        if requested_device == "cuda":
            try:
                candidate.fit(train[FEATURES], train[TARGET])
            except XGBoostError as error:
                print(f"Candidate {index} could not train on CUDA. Using CPU. {str(error).splitlines()[0]}", flush=True)
                estimator.set_params(device="cpu")
                candidate.fit(train[FEATURES], train[TARGET])
        else:
            candidate.fit(train[FEATURES], train[TARGET])
        if requested_device in {"cuda", "cpu"}:
            config = json.loads(estimator.get_booster().save_config())
            device = config["learner"]["generic_param"]["device"]
            # The small trained model can serve on the CPU even after CUDA training.
            estimator.set_params(device="cpu")
        scores = candidate.predict_proba(validation[FEATURES])[:, 1]
        ap = float(average_precision_score(validation[TARGET], scores))
        recorded_parameters = {
            key: value for key, value in estimator.get_params().items()
            if key in {"max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization",
                       "n_estimators", "max_depth", "min_child_weight", "reg_lambda", "learning_rate"}
        }
        run = {"candidate": index, "model": type(estimator).__name__, "trained_on": device,
               "validation_average_precision": ap, "parameters": recorded_parameters}
        runs.append(run)
        print(f"{index}: {run['model']} on {device}, validation AP {ap:.4f}", flush=True)
        if ap > best_ap:
            winner, winner_run, winner_scores, best_ap = candidate, run, scores, ap

    precision, recall, thresholds = precision_recall_curve(validation[TARGET], winner_scores)
    total = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], total, out=np.zeros_like(total), where=total > 0)
    threshold = float(thresholds[np.argmax(f1)])

    # Keep the test year out of model and operating-threshold selection.
    test = data.loc[data["Year"].eq(1996)]
    labels = test[TARGET]
    scores = winner.predict_proba(test[FEATURES])[:, 1]
    flagged = scores >= threshold
    report = {
        "model": winner_run["model"], "trained_on": winner_run["trained_on"],
        "features": FEATURES, "threshold": threshold,
        "scope": "Train on 1994 and Jan-Jun 1995. Tune on Jul-Dec 1995. Evaluate once on 1996.",
        "training_rows": len(train), "validation_rows": len(validation), "test_rows": len(test),
        "validation_average_precision": best_ap, "validation_f1_at_threshold": float(f1.max()),
        "test_average_precision": float(average_precision_score(labels, scores)),
        "test_f1": float(f1_score(labels, flagged)),
        "test_precision": float(precision_score(labels, flagged, zero_division=0)),
        "test_recall": float(recall_score(labels, flagged, zero_division=0)),
        "test_confusion_matrix_tn_fp_fn_tp": confusion_matrix(labels, flagged).ravel().tolist(),
        "selected_candidate": winner_run, "candidates": runs,
    }
    args.output.mkdir(parents=True)
    joblib.dump(winner, args.output / "fraud.joblib")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {report['model']}. 1996 AP={report['test_average_precision']:.4f}, "
          f"F1={report['test_f1']:.4f}.", flush=True)


if __name__ == "__main__":
    main()
