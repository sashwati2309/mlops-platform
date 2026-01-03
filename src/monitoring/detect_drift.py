import pandas as pd
from pathlib import Path
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from datetime import datetime
import json


REFERENCE_PATH = Path("data/reference/reference.csv")
PRODUCTION_PATH = Path("data/production.csv")
REPORTS_DIR = Path("reports")

def main():
    reference = pd.read_csv(REFERENCE_PATH)
    production = pd.read_csv(PRODUCTION_PATH)

    # Drop target if present
    if "target" in reference.columns:
        reference = reference.drop(columns=["target"])

    REPORTS_DIR.mkdir(exist_ok=True)

    report = Report(metrics=[
        DataDriftPreset()
    ])

    report.run(
        reference_data=reference,
        current_data=production
    )

    drift_summary = report.as_dict()
    dataset_drift = drift_summary["metrics"][0]["result"]["dataset_drift"]

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS_DIR / f"drift_report_{timestamp}.html"

    report.save_html(str(report_path))

    print(f"Drift report saved to {report_path}")
    summary_path = REPORTS_DIR / "drift_summary.json"

    with open(summary_path, "w") as f:
        json.dump(
            {
                "dataset_drift": dataset_drift,
                "report": report_path.name
            },
            f,
            indent=2
        )

    print(f"Drift summary saved to {summary_path}")


if __name__ == "__main__":
    main()
