"""Measure the trusted, already fitted fraud checkpoint on the 1996 test window."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from threadpoolctl import threadpool_limits

from training.train_fraud import FEATURES, NUMERIC, TARGET
from vericlaim.fraud_model import FraudModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/raw/fraud_oracle.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/fraud.joblib"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    model = FraudModel(args.checkpoint)
    if model.native_categories:
        parser.error("This benchmark expects the shipped scikit-learn pipeline.")
    data = pd.read_csv(args.csv)
    test = data.loc[data["Year"].eq(1996), [*FEATURES, TARGET]].reset_index(drop=True)
    if set(test[TARGET]) != {0, 1}:
        raise ValueError("The 1996 held-out window must contain both classes.")
    for name in FEATURES:
        if name not in NUMERIC:
            test[name] = test[name].fillna("missing").astype(str)
    inputs = test[FEATURES]
    timings, scores = [], []
    with threadpool_limits(limits=1):
        model.model.predict_proba(inputs.iloc[:1])
        for index in range(len(inputs)):
            row = inputs.iloc[index:index + 1]
            started = perf_counter()
            scores.append(float(model.model.predict_proba(row)[0, 1]))
            timings.append((perf_counter() - started) * 1000)
    scores = np.asarray(scores)
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError("The fraud model produced invalid scores.")
    labels = test[TARGET].to_numpy()
    flagged = scores >= model.threshold
    cuts = sorted({0, 0.005, 0.01, model.threshold, 0.025, 0.05, 0.1, 0.2, 0.5, 1})
    histogram, _ = np.histogram(scores, bins=cuts)
    false_positives = np.flatnonzero((labels == 0) & flagged)
    false_negatives = np.flatnonzero((labels == 1) & ~flagged)
    examples = {}
    for key, rows in (("false_positives", false_positives), ("false_negatives", false_negatives)):
        examples[key] = [
            {"test_position": int(row) + 1, "label": int(labels[row]),
             "score": float(scores[row]), "above_threshold": bool(flagged[row])}
            for row in rows[:5]
        ]
    report = {
        "split": "1996 held-out; threshold selected on July–December 1995",
        "score_meaning": "Historical classification risk indicator; probability calibration was not assessed.",
        "checkpoint": str(args.checkpoint), "rows": len(labels), "review_threshold": model.threshold,
        "precision": precision_score(labels, flagged, zero_division=0),
        "recall": recall_score(labels, flagged, zero_division=0), "f1": f1_score(labels, flagged, zero_division=0),
        "average_precision": average_precision_score(labels, scores),
        "confusion_matrix_tn_fp_fn_tp": confusion_matrix(labels, flagged, labels=[0, 1]).ravel().tolist(),
        "score_distribution": {"edges": cuts, "counts": histogram.tolist(), "mean": float(np.mean(scores))},
        "single_profile_cpu_ms": {"mean": float(np.mean(timings)), "p95": float(np.percentile(timings, 95))},
        **examples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"1996: {len(labels)} rows, precision {report['precision']:.2%}, recall {report['recall']:.2%}, F1 {report['f1']:.2%}.")


if __name__ == "__main__":
    main()
