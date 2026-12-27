"""Models, versions, policies and events."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from driftwise.api.schemas.common import Schema

DriftStatus = Literal["healthy", "warning", "drifting", "unknown"]
Metric = Literal[
    "accuracy", "f1_macro", "precision_macro", "recall_macro", "roc_auc_ovr", "log_loss"
]
Algorithm = Literal["random_forest", "gradient_boosting", "logistic_regression"]


class VersionRef(Schema):
    """Compact pointer to a version (used for champion / challenger)."""

    version: int = Field(examples=[3])
    metrics: dict[str, float] = Field(examples=[{"accuracy": 0.967, "f1_macro": 0.966}])
    promoted_at: datetime | None = None
    algorithm: str | None = Field(default=None, examples=["random_forest"])


class ModelSummary(Schema):
    """A managed model with its production state and health."""

    name: str = Field(examples=["iris-classifier"])
    display_name: str = Field(examples=["Iris classifier"])
    description: str = ""
    task: str = Field(examples=["classification"])
    dataset: str = Field(description="Built-in dataset name or `dataset:<id>`.", examples=["iris"])
    n_features: int = Field(examples=[4])
    class_names: list[str] = Field(examples=[["setosa", "versicolor", "virginica"]])
    champion: VersionRef | None = None
    challenger: VersionRef | None = None
    latest_version: int | None = None
    n_versions: int = 0
    drift_status: DriftStatus = "unknown"
    last_drift_check_at: datetime | None = None
    drift_share: float | None = None
    predictions_24h: int = 0
    live_accuracy: float | None = Field(
        default=None, description="Accuracy on labelled predictions of the last 7 days."
    )
    archived_at: datetime | None = Field(
        default=None, description="When the model was archived; null while it is in use."
    )
    created_at: datetime
    updated_at: datetime


class FeatureSchema(Schema):
    name: str = Field(examples=["petal_length"])
    dtype: str = "numeric"
    description: str = ""
    unit: str = Field(default="", examples=["cm"])


class ModelSchema(Schema):
    features: list[FeatureSchema]
    target: str | None = Field(examples=["species"])
    class_names: list[str]


class Policy(Schema):
    """Automation policy: drift checks, auto-retrain and the promotion gate."""

    model_name: str
    enabled: bool = Field(description="Run scheduled drift checks for this model.")
    drift_check_interval_minutes: int = Field(examples=[60])
    window_hours: int = Field(description="Production window compared with reference data.")
    min_samples: int = Field(description="Minimum predictions in the window to run a check.")
    drift_share_threshold: float = Field(description="Share of drifted features that flags drift.")
    ks_pvalue_threshold: float
    psi_threshold: float
    auto_retrain: bool = Field(description="Queue a retrain pipeline when drift is detected.")
    auto_promote: bool = Field(description="Promote candidates that pass the gate automatically.")
    promotion_metric: str = Field(examples=["accuracy"])
    promotion_min_delta: float = Field(description="Required improvement over the champion.")
    guardrail_metrics: list[str] = Field(
        description="Secondary metrics a candidate may not regress on while it beats the "
        "champion on `promotion_metric` (decision `guardrail_failed` otherwise).",
        examples=[["log_loss", "roc_auc_ovr"]],
    )
    guardrail_tolerance: float = Field(
        description="Largest allowed regression of each guardrail metric versus the champion, "
        "in the metric's own units (e.g. log loss may rise by at most this much).",
        examples=[0.05],
    )
    include_feedback: bool = Field(description="Train on labelled production data too.")
    accuracy_enabled: bool = Field(
        description="Run scheduled live accuracy checks (part `accuracy_alerts`)."
    )
    accuracy_floor: float | None = Field(
        description="Lowest acceptable live accuracy, 0 to 1; null for no absolute floor.",
        examples=[0.8],
    )
    accuracy_drop: float | None = Field(
        description="Largest allowed fall below the champion's hold-out accuracy, in accuracy "
        "points (0.05 = 5 points); null to use only the floor. With both, the higher "
        "threshold wins.",
        examples=[0.05],
    )
    accuracy_window_hours: int = Field(description="Labelled predictions of this many hours.")
    accuracy_min_labels: int = Field(description="Fewer labels than this decide nothing.")
    accuracy_action: Literal["alert", "retrain", "both"] = Field(
        description="When accuracy falls: `alert` (warning event for alert channels), "
        "`retrain` (queue a retrain, event as info) or `both`."
    )
    data_check_policy: Literal["warn", "block"] = Field(
        default="warn",
        description="What problems found by the data checks before training do: `warn` lets "
        "the training go on, `block` fails the job (feature `data_checks`).",
    )
    require_shadow: bool = Field(
        default=False,
        description="The gate also wants a passed shadow test against the champion (decision "
        "`shadow_not_passed` otherwise). A candidate that waits for one stays the challenger.",
    )
    shadow_min_samples: int = Field(
        default=200, description="Rows a shadow test must score with both versions."
    )
    shadow_min_agreement: float = Field(
        default=0.9,
        description="Lowest share of rows where both versions predict the same class; 0 does "
        "not check it.",
    )
    shadow_min_labeled: int = Field(
        default=0,
        description="Labelled rows needed to compare accuracy; 0 does not check accuracy.",
    )
    shadow_min_accuracy_delta: float = Field(
        default=0.0,
        description="Shadow accuracy minus champion accuracy on labelled rows must be at least "
        "this (0: at least as accurate; -0.01: at most one point worse).",
    )
    updated_at: datetime
    updated_by: str | None = None


class PolicyUpdate(Schema):
    """Policy fields to change; omitted or `null` fields keep their current value, except
    `accuracy_floor` and `accuracy_drop`, which `null` clears.

    Changing an `accuracy_*` field answers `403 feature_disabled` while the part
    `accuracy_alerts` is off."""

    enabled: bool | None = None
    drift_check_interval_minutes: int | None = Field(default=None, ge=1, le=10080)
    window_hours: int | None = Field(default=None, ge=1, le=2160)
    min_samples: int | None = Field(default=None, ge=2, le=1_000_000)
    drift_share_threshold: float | None = Field(default=None, ge=0.01, le=1.0)
    ks_pvalue_threshold: float | None = Field(default=None, ge=0.0001, le=0.5)
    psi_threshold: float | None = Field(default=None, ge=0.01, le=10.0)
    auto_retrain: bool | None = None
    auto_promote: bool | None = None
    promotion_metric: Metric | None = None
    promotion_min_delta: float | None = Field(default=None, ge=0.0, le=0.5)
    guardrail_metrics: list[Metric] | None = Field(
        default=None, max_length=6, description="An empty list switches guardrails off."
    )
    guardrail_tolerance: float | None = Field(default=None, ge=0.0, le=1.0)
    include_feedback: bool | None = None
    accuracy_enabled: bool | None = None
    accuracy_floor: float | None = Field(
        default=None, ge=0.0, le=1.0, description="`null` removes the floor."
    )
    accuracy_drop: float | None = Field(
        default=None, ge=0.0, le=0.5, description="`null` removes the relative rule."
    )
    accuracy_window_hours: int | None = Field(default=None, ge=1, le=2160)
    accuracy_min_labels: int | None = Field(default=None, ge=1, le=1_000_000)
    accuracy_action: Literal["alert", "retrain", "both"] | None = None
    data_check_policy: Literal["warn", "block"] | None = None
    require_shadow: bool | None = None
    shadow_min_samples: int | None = Field(default=None, ge=10, le=1_000_000)
    shadow_min_agreement: float | None = Field(default=None, ge=0.0, le=1.0)
    shadow_min_labeled: int | None = Field(default=None, ge=0, le=1_000_000)
    shadow_min_accuracy_delta: float | None = Field(default=None, ge=-1.0, le=1.0)


class ModelDetail(ModelSummary):
    """Summary plus the input schema and the automation policy."""

    schema_: ModelSchema = Field(alias="schema", serialization_alias="schema")
    policy: Policy
    reference_dataset_id: int | None = None
    ignored_columns: list[str] = Field(
        default_factory=list,
        description="Columns of the source upload the model does not use (non-numeric or "
        "boolean). Empty for built-in datasets or when the upload was deleted.",
        examples=[["color"]],
    )
    initial_job_id: int | None = Field(
        default=None, description="Training job queued on creation (only on POST /models)."
    )


class ModelCreate(Schema):
    name: str = Field(
        pattern=r"^[a-z0-9][a-z0-9._-]{1,62}$",
        description="Unique slug; also the MLflow registered-model name.",
        examples=["iris-classifier"],
    )
    display_name: str = Field(min_length=1, max_length=200, examples=["Iris classifier"])
    description: str = Field(default="", max_length=5000)
    dataset: str = Field(
        description="A built-in dataset (`iris`, `wine`, `breast_cancer`) or `dataset:<id>`.",
        examples=["iris"],
    )
    train_now: bool = Field(default=True, description="Queue a training job immediately.")
    algorithm: Algorithm | None = None
    target: str | None = Field(
        default=None,
        description="Target column for `dataset:<id>` (default: `target`, else the last column).",
    )


class ModelUpdate(Schema):
    display_name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=5000)


class ModelVersion(Schema):
    """A registered model version."""

    version: int
    run_id: str | None = None
    aliases: list[str] = Field(examples=[["champion"]])
    status: str = Field(description="candidate | champion | archived | rejected")
    metrics: dict[str, float]
    params: dict[str, str]
    tags: dict[str, str]
    algorithm: str | None = None
    created_at: datetime
    promoted_at: datetime | None = None
    promoted_by: str | None = None
    reason: str | None = None
    n_train: int | None = None
    n_production_rows: int = Field(0, description="Labelled production rows used in training.")
    trigger: str | None = Field(default=None, description="What started the training job.")


class ModelVersionDetail(ModelVersion):
    confusion_matrix: list[list[int]] = Field(description="Rows: true class; columns: predicted.")
    class_names: list[str]
    feature_importance: dict[str, float]


class PromoteRequest(Schema):
    reason: str | None = Field(default=None, max_length=500, examples=["Beats v2 on holdout"])


class RollbackRequest(Schema):
    version: int | None = Field(default=None, description="Default: the `previous` alias.")
    reason: str | None = Field(default=None, max_length=500)


class CompareResponse(Schema):
    versions: list[ModelVersionDetail]


class Event(Schema):
    id: int
    type: str = Field(examples=["model.promoted"])
    severity: Literal["info", "success", "warning", "error"]
    model_name: str | None = None
    title: str
    message: str
    payload: dict[str, Any]
    actor: str | None = None
    created_at: datetime


class ModelCardTextUpdate(Schema):
    """What editors write on a card. Fields that are left out keep their text."""

    purpose: str | None = Field(default=None, max_length=5000)
    intended_use: str | None = Field(default=None, max_length=5000)
    limitations: str | None = Field(default=None, max_length=5000)


class ModelCardText(Schema):
    purpose: str
    intended_use: str
    limitations: str
    updated_at: datetime | None = None
    updated_by: str | None = None


class CardTraining(Schema):
    source: str | None = Field(description="Built-in dataset name or `dataset:<id>`.")
    reference_dataset_id: int | None
    reference_dataset_name: str | None = Field(description="Null once the dataset is deleted.")
    n_reference_rows: int | None
    n_train: int | None
    n_test: int | None
    n_production_rows: int | None
    target: str | None
    features: list[str]
    class_names: list[str]
    trigger: str | None
    started_by: str | None
    job_id: int | None


class CardChampion(Schema):
    """The champion this version was compared with when it was trained."""

    version: int
    metrics: dict[str, float]
    same_data: bool = Field(description="Scored on the same held-back rows as this version.")


class CardGate(Schema):
    passed: bool
    reason: str | None = Field(examples=["beats_champion"])
    message: str | None


class CardApproval(Schema):
    approved_by: str | None
    approved_at: datetime
    automatic: bool = Field(description="Promoted by the gate, not by a person.")
    reason: str | None


class CardDrift(Schema):
    report_id: int
    status: DriftStatus
    n_drifted: int
    n_features: int
    checked_at: datetime


class CardLive(Schema):
    accuracy: float
    n_labeled: int
    days: int


class ModelCard(Schema):
    """One page about a version. Null means that the fact was not recorded."""

    model_name: str
    display_name: str
    description: str
    task: str
    version: int
    status: str = Field(description="candidate | champion | archived | rejected")
    trained_at: datetime | None
    generated_at: datetime
    text: ModelCardText
    training: CardTraining
    algorithm: str | None
    hyperparams: dict[str, str]
    metrics: dict[str, float]
    champion: CardChampion | None
    gate: CardGate | None
    approval: CardApproval | None = Field(description="Null when it never became champion.")
    drift: CardDrift | None = Field(description="Latest drift report of this version.")
    live: CardLive | None = Field(description="Labelled predictions of this version.")
