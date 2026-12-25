import os
import joblib
import numpy as np
import pandas as pd
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def generate_churn_data(n_samples: int = 1000, drifted: bool = False, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    if not drifted:
        tenure = rng.integers(1, 72, size=n_samples)
        monthly_charges = rng.uniform(20.0, 100.0, size=n_samples)
    else:
        tenure = rng.integers(1, 18, size=n_samples)
        monthly_charges = rng.uniform(75.0, 130.0, size=n_samples)

    total_charges = tenure * monthly_charges + rng.normal(0, 25, size=n_samples)
    total_charges = np.clip(total_charges, 0, None)

    logits = -1.2 - 0.04 * tenure + 0.03 * monthly_charges
    probs = 1 / (1 + np.exp(-logits))
    churn = (rng.uniform(0, 1, size=n_samples) < probs).astype(int)

    return pd.DataFrame({
        "tenure": tenure,
        "MonthlyCharges": np.round(monthly_charges, 2),
        "TotalCharges": np.round(total_charges, 2),
        "Churn": churn,
    })


def prepare_datasets(data_dir: str = "data") -> tuple[str, str]:
    os.makedirs(data_dir, exist_ok=True)
    baseline_path = os.path.join(data_dir, "baseline.csv")
    drifted_path = os.path.join(data_dir, "drifted_batch.csv")

    if not os.path.exists(baseline_path):
        generate_churn_data(n_samples=1200, drifted=False, seed=42).to_csv(baseline_path, index=False)
    if not os.path.exists(drifted_path):
        generate_churn_data(n_samples=400, drifted=True, seed=99).to_csv(drifted_path, index=False)

    return baseline_path, drifted_path


def train_and_log(
    data_path: str,
    model_name: str = "churn-classifier",
    n_estimators: int = 100,
    max_depth: int = 6,
    experiment_name: str = "churn-mlops-pipeline",
    run_name: str = "training-run",
) -> dict:
    df = pd.read_csv(data_path)
    X = df[["tenure", "MonthlyCharges", "TotalCharges"]]
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
        )
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "f1": round(float(f1_score(y_test, preds)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        }

        mlflow.log_params({
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "data_path": data_path,
            "rows": len(df),
        })
        mlflow.log_metrics(metrics)

        os.makedirs("artifacts", exist_ok=True)
        model_path = os.path.join("artifacts", f"{model_name}.joblib")
        joblib.dump(model, model_path)
        mlflow.log_artifact(model_path, artifact_path="model")

        return {
            "run_id": run.info.run_id,
            "metrics": metrics,
            "model_name": model_name,
            "model_path": model_path,
        }


if __name__ == "__main__":
    baseline_path, _ = prepare_datasets()
    result = train_and_log(baseline_path, run_name="baseline-champion")
    print("Training complete:")
    print(result)