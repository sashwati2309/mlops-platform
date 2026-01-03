import json
import subprocess
from pathlib import Path

DRIFT_SUMMARY_PATH = Path("reports/drift_summary.json")

def main():
    if not DRIFT_SUMMARY_PATH.exists():
        raise RuntimeError("Drift summary not found. Run drift detection first.")

    with open(DRIFT_SUMMARY_PATH) as f:
        summary = json.load(f)

    dataset_drift = summary.get("dataset_drift")

    if not dataset_drift:
        print("No drift detected. Skipping retraining.")
        return

    print("Drift detected. Triggering retraining...")

    # Trigger trainer container
    subprocess.run(
        [
            "docker",
            "compose",
            "run",
            "--rm",
            "trainer"
        ],
        check=True
    )

    print("Retraining completed successfully.")

if __name__ == "__main__":
    main()
