from mlflow.tracking import MlflowClient


def evaluate_and_promote(
    experiment_name: str = "churn-mlops-pipeline",
    model_name: str = "churn-classifier",
    metric_key: str = "f1",
    min_improvement: float = 0.0,
) -> dict:
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found.")

    all_by_time = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["attributes.start_time DESC"],
    )
    if not all_by_time:
        raise ValueError("No runs found to evaluate.")

    challenger = all_by_time[0]
    challenger_score = float(challenger.data.metrics.get(metric_key, 0.0))

    prior_runs = [r for r in all_by_time[1:] if r.data.tags.get("role") == "champion"]
    champion = prior_runs[0] if prior_runs else None

    if champion is None:
        client.set_tag(challenger.info.run_id, "role", "champion")
        return {
            "decision": "PROMOTED_INITIAL_CHAMPION",
            "model_name": model_name,
            "run_id": challenger.info.run_id,
            metric_key: challenger_score,
        }

    champion_score = float(champion.data.metrics.get(metric_key, 0.0))
    threshold = champion_score + min_improvement

    if challenger_score >= threshold:
        client.set_tag(champion.info.run_id, "role", "archived")
        client.set_tag(challenger.info.run_id, "role", "champion")
        decision = "PROMOTED_CHALLENGER"
    else:
        client.set_tag(challenger.info.run_id, "role", "rejected")
        decision = "KEPT_CHAMPION"

    return {
        "decision": decision,
        "model_name": model_name,
        "champion_run_id": champion.info.run_id,
        "champion_score": champion_score,
        "challenger_run_id": challenger.info.run_id,
        "challenger_score": challenger_score,
        "metric": metric_key,
    }


if __name__ == "__main__":
    summary = evaluate_and_promote()
    print("Evaluation result:")
    print(summary)