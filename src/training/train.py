import argparse
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
from pathlib import Path
from pathlib import Path

# mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("iris-classifier")
print("MLFLOW_TRACKING_URI =", mlflow.get_tracking_uri())

def main(n_estimators: int, max_depth: int):

    # 1. Load data (simple, deterministic dataset for now)
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )


    REFERENCE_DIR = Path("data/reference")
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)

    reference_path = REFERENCE_DIR / "reference.csv"
    X_train.to_csv(reference_path, index=False)

    print(f"Reference data saved to {reference_path}")


    # 2. Train model
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    )
    model.fit(X_train, y_train)

    # 3. Evaluate
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)



    # 4. Save & log model artifact
    with mlflow.start_run():
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("accuracy", acc)

        # mlflow.sklearn.log_model(model, artifact_path="model")
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name="IrisClassifier"
        )




    print(f"Training complete. Accuracy: {acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=5)

    args = parser.parse_args()

    main(args.n_estimators, args.max_depth)
