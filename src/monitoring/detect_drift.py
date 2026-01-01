import pandas as pd
from pathlib import Path
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from datetime import datetime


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

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS_DIR / f"drift_report_{timestamp}.html"

    report.save_html(str(report_path))

    print(f"Drift report saved to {report_path}")

if __name__ == "__main__":
    main()
