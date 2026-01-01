import os
import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging
import time


FEATURE_NAME_MAPPING = {
    "sepal_length": "sepal length (cm)",
    "sepal_width": "sepal width (cm)",
    "petal_length": "petal length (cm)",
    "petal_width": "petal width (cm)",
}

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

@app.post("/predict")
def predict(request: PredictRequest):
    start_time = time.time()

    try:
        mapped_features = {
            FEATURE_NAME_MAPPING[k]: v
            for k, v in request.features.items()
        }

        df = pd.DataFrame([mapped_features])
        prediction = model.predict(df)

        latency_ms = (time.time() - start_time) * 1000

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
