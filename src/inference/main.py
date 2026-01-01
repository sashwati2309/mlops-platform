import os
import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging
import time
import re
from pathlib import Path
import csv

PRODUCTION_DATA_PATH = Path("data/production.csv")


FEATURE_NAME_MAPPING = {
    "sepal_length": "sepal length (cm)",
    "sepal_width": "sepal width (cm)",
    "petal_length": "petal length (cm)",
    "petal_width": "petal width (cm)",
}


def sanitize_metric_name(name: str) -> str:
    """
    Make feature names safe for MLflow metric logging.
    """
    name = name.lower()
    name = re.sub(r"[^\w\-./ ]", "", name)   # remove invalid chars like ()
    name = name.replace(" ", "_")
    return name

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("inference")

class PredictRequest(BaseModel):
    features: dict
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MLFLOW_REGISTRY_URI = os.getenv("MLFLOW_REGISTRY_URI", MLFLOW_TRACKING_URI)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_registry_uri(MLFLOW_REGISTRY_URI)

MODEL_NAME = "IrisClassifier"
MODEL_STAGE = "Production"

def load_production_model():
    try:
        model_uri = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
        return mlflow.pyfunc.load_model(model_uri)
    except Exception as e:
        raise RuntimeError("No Production model available") from e

print("Starting inference service — loading Production model...")
model = load_production_model()


app = FastAPI(title="Production Inference API")

def append_production_row(features: dict):
    PRODUCTION_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = PRODUCTION_DATA_PATH.exists()

    with PRODUCTION_DATA_PATH.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=features.keys())

        if not file_exists:
            writer.writeheader()

        writer.writerow(features)


@app.post("/predict")
def predict(request: PredictRequest):
    start_time = time.time()

    try:
        mapped_features = {
            FEATURE_NAME_MAPPING[k]: v
            for k, v in request.features.items()
        }
        append_production_row(mapped_features)

        df = pd.DataFrame([mapped_features])
        prediction = model.predict(df)

        latency_ms = (time.time() - start_time) * 1000

        try:
            with mlflow.start_run(run_name="inference"):
                mlflow.log_metric("latency_ms", latency_ms)
                mlflow.log_metric("prediction", int(prediction[0]))

                for feature, value in mapped_features.items():
                    safe_feature = sanitize_metric_name(feature)
                    mlflow.log_metric(f"feature_{safe_feature}", value)
        except Exception as log_err:
            logger.warning(f"MLflow telemetry logging failed: {log_err}")


        logger.info(
            f"prediction={prediction.tolist()} latency_ms={latency_ms:.2f}"
        )

        return {
            "prediction": prediction.tolist(),
            "latency_ms": latency_ms
        }

    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(e)}"
        )

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "stage": MODEL_STAGE
    }
