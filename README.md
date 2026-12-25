\# churn-mlops-pipeline



!\[CI](https://github.com/narasimhaaruru05-netizen/churn-mlops-pipeline/actions/workflows/ci.yml/badge.svg)



Self-healing MLOps pipeline for customer churn prediction with automated KS-test drift detection, challenger retraining, MLflow experiment tracking, artifact serialization (`joblib`), champion/challenger promotion logic, unit tests (`pytest`), and GitHub Actions CI.



\## Architecture



\- `src/train.py`: Generates baseline/drifted churn batches, trains a `RandomForestClassifier`, logs parameters/metrics to MLflow, and saves the serialized model under `artifacts/`.

\- `src/evaluate.py`: Compares the latest challenger run against the current MLflow `champion` tag using F1 score and promotes/archives/rejects accordingly.

\- `src/pipeline.py`: CLI orchestrator that runs drift detection, triggers retraining on drift, and evaluates promotion.

\- `tests/test\_pipeline.py`: Unit tests for data schema and drift detection.

\- `.github/workflows/ci.yml`: Automated `pytest` check on pushes and pull requests.



\## Quickstart (Windows CMD)



```bat

python -m venv venv

venv\\Scripts\\activate

python -m pip install -r requirements.txt

python src\\train.py

python src\\evaluate.py

python src\\pipeline.py run

python -m pytest -v

```

