import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train import generate_churn_data
from pipeline import detect_drift


def test_generate_churn_data_schema_and_drift():
    base_df = generate_churn_data(n_samples=200, drifted=False, seed=1)
    drift_df = generate_churn_data(n_samples=200, drifted=True, seed=2)

    expected_cols = {"tenure", "MonthlyCharges", "TotalCharges", "Churn"}
    assert expected_cols.issubset(base_df.columns)
    assert len(base_df) == 200
    assert len(drift_df) == 200


def test_detect_drift_flags_shifted_batch(tmp_path):
    base_path = tmp_path / "base.csv"
    drift_path = tmp_path / "drift.csv"

    generate_churn_data(n_samples=300, drifted=False, seed=10).to_csv(base_path, index=False)
    generate_churn_data(n_samples=300, drifted=True, seed=20).to_csv(drift_path, index=False)

    report = detect_drift(str(base_path), str(drift_path), alpha=0.05)
    assert report["any_drift"] is True
    assert report["features"]["MonthlyCharges"]["drift_detected"] is True