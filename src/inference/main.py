import os
import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


FEATURE_NAME_MAPPING = {
    "sepal_length": "sepal length (cm)",
    "sepal_width": "sepal width (cm)",
    "petal_length": "petal length (cm)",
    "petal_width": "petal width (cm)",
}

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
    try:
        # Convert input JSON to DataFrame
        mapped_features = {
            FEATURE_NAME_MAPPING[k]: v
            for k, v in request.features.items()
        }

        df = pd.DataFrame([mapped_features])


        # Run inference
        prediction = model.predict(df)

        # Return JSON-serializable output
        return {
            "prediction": prediction.tolist()
        }

    except Exception as e:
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
