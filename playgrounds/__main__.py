"""Run all initial experiments without a notebook application."""

import argparse
import json
from pathlib import Path

from playgrounds.experiments import decision_table, run_baseline, run_rule_examples
from playgrounds.vehide import inspect_dataset
from vericlaim.settings import PROJECT_ROOT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vehide-root", type=Path, default=PROJECT_ROOT / "data/vehide"
    )
    parser.add_argument(
        "--output", type=Path, help="Optionally save the experiment outputs."
    )
    args = parser.parse_args()

    baseline = run_baseline()
    experiments = run_rule_examples()
    dataset_report = inspect_dataset(args.vehide_root)

    print("Supplied development cases")
    print(decision_table(baseline))
    for name, output in experiments.items():
        decision = output["decision"]
        print(
            f"\n{name}: {decision['decision']} / {decision['route']}; risk={decision['fraud_score']:.2f}"
        )
        print(decision["explanation"])
    print("\nVehiDE inspection")
    print(json.dumps(dataset_report, indent=2, ensure_ascii=False))

    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        reports = {
            "baseline": baseline,
            "rule_examples": experiments,
            "vehide": dataset_report,
        }
        for name, report in reports.items():
            text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
            (args.output / f"{name}.json").write_text(text + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
