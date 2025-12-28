import os
import mlflow
from mlflow.tracking import MlflowClient


MODEL_NAME = "IrisClassifier"
METRIC_NAME = "accuracy"

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
REGISTRY_URI = os.getenv("MLFLOW_REGISTRY_URI", TRACKING_URI)
IMPROVEMENT_THRESHOLD = float(os.getenv("PROMOTION_MIN_DELTA", "0.0"))
DRY_RUN = os.getenv("PROMOTION_DRY_RUN", "false").lower() == "true"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(REGISTRY_URI)

client = MlflowClient(
    tracking_uri=TRACKING_URI,
    registry_uri=REGISTRY_URI
)

def get_latest_model_version():
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        raise RuntimeError("No model versions found")

    return max(versions, key=lambda v: int(v.version))


def get_production_model():
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    for v in versions:
        if v.current_stage == "Production":
            return v
    return None


def get_run_metric(run_id: str, metric: str) -> float:
    run = client.get_run(run_id)
    return run.data.metrics.get(metric)


def promote_if_better():
    if "PROMOTION_MIN_DELTA" not in os.environ:
        raise RuntimeError("PROMOTION_MIN_DELTA must be set explicitly")

    candidate = get_latest_model_version()

    # Idempotency guard
    if candidate.current_stage == "Production":
        print("Candidate is already in Production. Skipping.")
        return

    candidate_metric = get_run_metric(candidate.run_id, METRIC_NAME)
    prod = get_production_model()

    with mlflow.start_run(run_name="model_promotion"):
        mlflow.log_param("model_name", MODEL_NAME)
        mlflow.log_param("candidate_version", candidate.version)
        mlflow.log_metric("candidate_accuracy", candidate_metric)

        # --- CASE 1: No production model exists ---
        if prod is None:
            print("No Production model found. Promoting candidate.")

            if DRY_RUN:
                print("DRY RUN: Promotion skipped")
                return

            client.transition_model_version_stage(
                name=MODEL_NAME,
                version=candidate.version,
                stage="Production",
                archive_existing_versions=True
            )

            client.set_model_version_tag(
                name=MODEL_NAME,
                version=candidate.version,
                key="promotion_status",
                value="promoted"
            )
            client.set_model_version_tag(
                name=MODEL_NAME,
                version=candidate.version,
                key="promotion_reason",
                value="no_existing_production_model"
            )

            return

        # --- CASE 2: Compare against production ---
        prod_metric = get_run_metric(prod.run_id, METRIC_NAME)
        mlflow.log_metric("production_accuracy", prod_metric)

        print(f"Candidate accuracy: {candidate_metric}")
        print(f"Production accuracy: {prod_metric}")
        print(f"Promotion threshold: {IMPROVEMENT_THRESHOLD}")

        if candidate_metric > prod_metric + IMPROVEMENT_THRESHOLD:
            print("Candidate is better. Promoting to Production.")

            if DRY_RUN:
                print("DRY RUN: Promotion skipped")
                return

            client.transition_model_version_stage(
                name=MODEL_NAME,
                version=candidate.version,
                stage="Production",
                archive_existing_versions=True
            )

            client.set_model_version_tag(
                name=MODEL_NAME,
                version=candidate.version,
                key="promotion_status",
                value="promoted"
            )
            client.set_model_version_tag(
                name=MODEL_NAME,
                version=candidate.version,
                key="promotion_reason",
                value="better_accuracy"
            )
            client.set_model_version_tag(
                name=MODEL_NAME,
                version=candidate.version,
                key="promotion_metric",
                value=METRIC_NAME
            )

        else:
            print("Candidate is not better. Keeping current Production model.")

            client.set_model_version_tag(
                name=MODEL_NAME,
                version=candidate.version,
                key="promotion_status",
                value="rejected"
            )
            client.set_model_version_tag(
                name=MODEL_NAME,
                version=candidate.version,
                key="promotion_reason",
                value="did_not_beat_production"
            )


if __name__ == "__main__":
    promote_if_better()
