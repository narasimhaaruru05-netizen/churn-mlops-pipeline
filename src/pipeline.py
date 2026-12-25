import argparse
import json
import pandas as pd
from scipy.stats import ks_2samp

from train import prepare_datasets, train_and_log
from evaluate import evaluate_and_promote


def detect_drift(baseline_path: str, batch_path: str, alpha: float = 0.05) -> dict:
    base_df = pd.read_csv(baseline_path)
    batch_df = pd.read_csv(batch_path)

    features = ["tenure", "MonthlyCharges", "TotalCharges"]
    report = {}
    any_drift = False

    for col in features:
        stat, p_value = ks_2samp(base_df[col], batch_df[col])
        drifted = bool(p_value < alpha)
        if drifted:
            any_drift = True
        report[col] = {
            "ks_stat": round(float(stat), 4),
            "p_value": round(float(p_value), 6),
            "drift_detected": drifted,
        }

    return {"alpha": alpha, "any_drift": any_drift, "features": report}


def run_pipeline(retrain_on_drift: bool = True, alpha: float = 0.05) -> dict:
    baseline_path, drifted_path = prepare_datasets()
    drift_report = detect_drift(baseline_path, drifted_path, alpha=alpha)

    result = {"drift": drift_report, "retrained": False, "evaluation": None}

    if drift_report["any_drift"] and retrain_on_drift:
        combined_path = "data/retrain_batch.csv"
        combined_df = pd.concat(
            [pd.read_csv(baseline_path), pd.read_csv(drifted_path)],
            ignore_index=True,
        )
        combined_df.to_csv(combined_path, index=False)

        train_info = train_and_log(
            data_path=combined_path,
            n_estimators=150,
            max_depth=8,
            run_name="challenger-retrained",
        )
        eval_info = evaluate_and_promote(metric_key="f1")
        result["retrained"] = True
        result["challenger"] = train_info
        result["evaluation"] = eval_info

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-healing MLOps churn pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Run drift check, retrain if drifted, and evaluate")
    run_cmd.add_argument("--alpha", type=float, default=0.05)
    run_cmd.add_argument("--no-retrain", action="store_true")

    args = parser.parse_args()
    if args.command == "run":
        output = run_pipeline(retrain_on_drift=not args.no_retrain, alpha=args.alpha)
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()