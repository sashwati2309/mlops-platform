# MLOps Platform

An end-to-end MLOps platform designed and implemented to reflect real-world,
production-grade machine learning systems.

This project incrementally builds a governed ML lifecycle — from training
to controlled model promotion — using industry-standard tools and patterns.

---

## Architecture Overview

The platform is intentionally decomposed into independent, containerized
execution units:

- **Training** – Offline batch job that trains models and logs experiments
- **Experiment Tracking** – MLflow for metrics, artifacts, and lineage
- **Model Registry** – MLflow Model Registry for lifecycle management
- **Promotion / Governance** – Automated, metric-driven model promotion
- **Artifact Storage** – MinIO (S3-compatible)

Each responsibility is isolated to prevent unsafe coupling between
experimentation and production release.

---

## Repository Structure

```text
.
├── src/
│   ├── training/
│   │   └── train.py                 # Offline model training
│   └── promotion/
│       └── evaluate_promote.py      # Model evaluation & promotion logic
├── docker/
│   ├── Dockerfile.trainer           # Training container
│   └── Dockerfile.promoter          # Promotion / governance container
├── docker-compose.yml               # Local orchestration (MLflow, MinIO, jobs)
└── README.md
