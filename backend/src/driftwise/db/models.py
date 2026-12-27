"""SQLAlchemy 2.0 ORM models (``docs/design/SPEC.md`` §6).

All timestamps are timezone-aware UTC (:class:`~driftwise.db.base.UTCDateTime`) and JSON columns
use the portable :class:`sqlalchemy.JSON` type, so the same schema runs on SQLite and Postgres.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from driftwise.core.promotion import DEFAULT_GUARDRAIL_METRICS
from driftwise.db.base import Base, UTCDateTime, utcnow

ROLES = ("viewer", "editor", "admin")
JOB_TYPES = (
    "train",
    "drift_check",
    "retrain_pipeline",
    "simulate_traffic",
    "seed_demo",
    "batch_predict",
    "accuracy_check",
    "tune",
    "demo_story",
)
JOB_STATUSES = ("queued", "running", "succeeded", "failed", "cancelled")
JOB_TRIGGERS = ("manual", "schedule", "drift", "accuracy", "api", "seed")
PREDICTION_SOURCES = ("api", "ui", "simulator")
DATASET_KINDS = ("reference", "training", "upload")
SEVERITIES = ("info", "success", "warning", "error")
SHADOW_STATUSES = ("running", "stopped", "completed")
ALERT_KINDS = ("slack", "webhook")


def _uuid() -> str:
    return str(uuid.uuid4())


class User(Base):
    """A console user. Roles are ordered ``viewer`` < ``editor`` < ``admin``."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True)
    name: Mapped[str] = mapped_column(String(200), default="")
    hashed_password: Mapped[str] = mapped_column(String(200))
    role: Mapped[str] = mapped_column(String(20), default="viewer")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    last_login_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    # Spec addition (P6-01): access tokens issued before this instant are rejected, so a
    # password reset signs the user out everywhere.
    password_changed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)

    api_keys: Mapped[list[ApiKey]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class ApiKey(Base):
    """A machine credential. Only a SHA-256 hash of the key is stored; ``prefix`` is displayed."""

    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    prefix: Mapped[str] = mapped_column(String(16), index=True)
    hashed_key: Mapped[str] = mapped_column(String(128), unique=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    last_used_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    #: ``read`` | ``predict`` | ``full``; only ever narrows the owner's role.
    access: Mapped[str] = mapped_column(String(16), default="full", server_default="full")
    expires_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)

    user: Mapped[User] = relationship(back_populates="api_keys")


class FeatureSwitch(Base):
    """An admin's choice for an optional part (see ``services/features.py``); absent = default."""

    __tablename__ = "feature_switches"

    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    updated_by: Mapped[str | None] = mapped_column(String(320), nullable=True)


class Dataset(Base):
    """A CSV stored under ``DATA_DIR`` (reference data, training data or a plain upload)."""

    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    model_name: Mapped[str | None] = mapped_column(String(200), nullable=True, index=True)
    kind: Mapped[str] = mapped_column(String(20), default="upload")
    path: Mapped[str] = mapped_column(String(1024))
    n_rows: Mapped[int] = mapped_column(Integer, default=0)
    n_cols: Mapped[int] = mapped_column(Integer, default=0)
    columns: Mapped[list[str]] = mapped_column(JSON, default=list)
    profile: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    #: The newest data check that looked at this file (``core/data_checks.py``; migration 0012).
    checks: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_by: Mapped[str | None] = mapped_column(String(320), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class MLModel(Base):
    """A managed model. ``name`` equals the MLflow registered-model name."""

    __tablename__ = "ml_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    display_name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    task: Mapped[str] = mapped_column(String(40), default="classification")
    dataset: Mapped[str] = mapped_column(String(200))
    schema: Mapped[dict[str, Any]] = mapped_column(JSON)
    reference_dataset_id: Mapped[int | None] = mapped_column(
        ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True
    )
    #: Set while the model is archived: hidden from lists, no jobs, no predictions (migration 0006).
    archived_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)

    reference_dataset: Mapped[Dataset | None] = relationship()


class Prediction(Base):
    """One served prediction, optionally labelled later with ground truth (feedback)."""

    __tablename__ = "predictions"
    __table_args__ = (Index("ix_predictions_model_created", "model_name", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    model_name: Mapped[str] = mapped_column(String(200), index=True)
    model_version: Mapped[int] = mapped_column(Integer)
    features: Mapped[dict[str, Any]] = mapped_column(JSON)
    prediction: Mapped[str] = mapped_column(String(200))
    class_index: Mapped[int] = mapped_column(Integer)
    probabilities: Mapped[dict[str, float] | None] = mapped_column(JSON, nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source: Mapped[str] = mapped_column(String(20), default="api")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)
    label: Mapped[str | None] = mapped_column(String(200), nullable=True)
    # Indexed for the "labelled in the last 24 h" KPI (P6-02).
    label_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True, index=True)


class Job(Base):
    """A unit of background work claimed atomically by a worker."""

    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_status_created", "status", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    type: Mapped[str] = mapped_column(String(40))
    model_name: Mapped[str | None] = mapped_column(String(200), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(20), default="queued")
    trigger: Mapped[str] = mapped_column(String(20), default="manual")
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    logs: Mapped[str] = mapped_column(Text, default="")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    created_by: Mapped[str | None] = mapped_column(String(320), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    # Spec additions: which worker holds the job, and a cooperative cancel flag for running jobs.
    worker_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    #: Data checks run before training (migration 0012); kept when the job fails on them.
    data_checks: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)


class DriftReport(Base):
    """Result of one drift check: reference data vs. a window of production predictions."""

    __tablename__ = "drift_reports"
    __table_args__ = (Index("ix_drift_reports_model_created", "model_name", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(200), index=True)
    model_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    job_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    window_start: Mapped[datetime] = mapped_column(UTCDateTime)
    window_end: Mapped[datetime] = mapped_column(UTCDateTime)
    n_reference: Mapped[int] = mapped_column(Integer)
    n_current: Mapped[int] = mapped_column(Integer)
    dataset_drift: Mapped[bool] = mapped_column(Boolean)
    drift_share: Mapped[float] = mapped_column(Float)
    n_drifted: Mapped[int] = mapped_column(Integer)
    n_features: Mapped[int] = mapped_column(Integer)
    result: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class Event(Base):
    """Audit/activity log entry shown in the console's activity feed."""

    __tablename__ = "events"
    # The per-model activity feed filters by model and pages newest first (P6-02); the composite
    # index also serves plain model lookups, so it replaces the single-column one.
    __table_args__ = (Index("ix_events_model_created", "model_name", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    type: Mapped[str] = mapped_column(String(60), index=True)
    severity: Mapped[str] = mapped_column(String(20), default="info")
    model_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    title: Mapped[str] = mapped_column(String(300))
    message: Mapped[str] = mapped_column(Text, default="")
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    actor: Mapped[str | None] = mapped_column(String(320), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)


class AlertChannel(Base):
    """A webhook that receives matching events (migration 0005)."""

    __tablename__ = "alert_channels"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    kind: Mapped[str] = mapped_column(String(20), default="webhook")
    #: Write-only in the API: the URL of a Slack webhook is a credential.
    url: Mapped[str] = mapped_column(Text)
    secret: Mapped[str | None] = mapped_column(Text, nullable=True)
    min_severity: Mapped[str] = mapped_column(String(20), default="warning")
    #: Event types or prefixes such as ``drift.``; empty means every type.
    event_types: Mapped[list[str]] = mapped_column(JSON, default=list)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_by: Mapped[str | None] = mapped_column(String(320), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    last_success_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_error_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)


class AlertDelivery(Base):
    """One event on its way to one channel (transactional outbox, see ``services.alerts``)."""

    __tablename__ = "alert_deliveries"
    __table_args__ = (Index("ix_alert_deliveries_status_next", "status", "next_attempt_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    channel_id: Mapped[int] = mapped_column(
        ForeignKey("alert_channels.id", ondelete="CASCADE"), index=True
    )
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"))
    status: Mapped[str] = mapped_column(String(20), default="pending")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    next_attempt_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)


class Policy(Base):
    """Per-model automation policy: drift checks, auto-retrain and the promotion gate."""

    __tablename__ = "policies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(200), unique=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    drift_check_interval_minutes: Mapped[int] = mapped_column(Integer, default=60)
    window_hours: Mapped[int] = mapped_column(Integer, default=24)
    min_samples: Mapped[int] = mapped_column(Integer, default=50)
    drift_share_threshold: Mapped[float] = mapped_column(Float, default=0.5)
    ks_pvalue_threshold: Mapped[float] = mapped_column(Float, default=0.05)
    psi_threshold: Mapped[float] = mapped_column(Float, default=0.2)
    auto_retrain: Mapped[bool] = mapped_column(Boolean, default=True)
    auto_promote: Mapped[bool] = mapped_column(Boolean, default=True)
    promotion_metric: Mapped[str] = mapped_column(String(40), default="accuracy")
    promotion_min_delta: Mapped[float] = mapped_column(Float, default=0.005)
    #: Secondary metrics a candidate may not regress on (migration 0004).
    guardrail_metrics: Mapped[list[str]] = mapped_column(
        JSON, default=lambda: list(DEFAULT_GUARDRAIL_METRICS)
    )
    guardrail_tolerance: Mapped[float] = mapped_column(Float, default=0.05)
    include_feedback: Mapped[bool] = mapped_column(Boolean, default=True)
    # Live accuracy checks (migration 0011, see ``services/accuracy.py``).
    accuracy_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    #: Lowest acceptable live accuracy, 0 to 1; ``None`` = no absolute floor.
    accuracy_floor: Mapped[float | None] = mapped_column(Float, nullable=True)
    #: Largest allowed fall below the champion's hold-out accuracy, in accuracy points.
    accuracy_drop: Mapped[float | None] = mapped_column(Float, nullable=True, default=0.05)
    accuracy_window_hours: Mapped[int] = mapped_column(Integer, default=24)
    accuracy_min_labels: Mapped[int] = mapped_column(Integer, default=30)
    #: ``alert`` | ``retrain`` | ``both``
    accuracy_action: Mapped[str] = mapped_column(String(20), default="alert")
    #: ``warn`` or ``block``: what a failed data check before training does (migration 0012).
    data_check_policy: Mapped[str] = mapped_column(
        String(10), default="warn", server_default="warn"
    )
    #: The gate also wants a passed shadow test against the champion (migration 0013).
    require_shadow: Mapped[bool] = mapped_column(Boolean, default=False)
    shadow_min_samples: Mapped[int] = mapped_column(Integer, default=200)
    shadow_min_agreement: Mapped[float] = mapped_column(Float, default=0.9)
    shadow_min_labeled: Mapped[int] = mapped_column(Integer, default=0)
    shadow_min_accuracy_delta: Mapped[float] = mapped_column(Float, default=0.0)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)
    updated_by: Mapped[str | None] = mapped_column(String(320), nullable=True)


class AccuracyCheck(Base):
    """Result of one live accuracy check of the champion (migration 0011)."""

    __tablename__ = "accuracy_checks"
    __table_args__ = (Index("ix_accuracy_checks_model_created", "model_name", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(200))
    #: The champion whose labelled predictions were counted; ``None`` without a champion.
    model_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    job_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    window_start: Mapped[datetime] = mapped_column(UTCDateTime)
    window_end: Mapped[datetime] = mapped_column(UTCDateTime)
    n_labeled: Mapped[int] = mapped_column(Integer, default=0)
    n_correct: Mapped[int] = mapped_column(Integer, default=0)
    accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    #: The champion's accuracy on its hold-out data when it was trained.
    baseline: Mapped[float | None] = mapped_column(Float, nullable=True)
    #: The accuracy below which the check counts as ``low`` (the stricter of floor and drop).
    threshold: Mapped[float | None] = mapped_column(Float, nullable=True)
    #: ``ok`` | ``low`` | ``insufficient_labels`` | ``no_threshold`` | ``no_champion``
    status: Mapped[str] = mapped_column(String(30))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class ShadowTest(Base):
    """A candidate version scoring a sample of live requests next to the champion (0013).

    ``status`` is ``running`` until someone stops it (``stopped``) or it ends by itself
    (``completed``: request budget used, end time reached, or, for a test the gate started,
    enough evidence collected). Counters are written by the background scorer, never by the
    request that was sampled.
    """

    __tablename__ = "shadow_tests"
    __table_args__ = (Index("ix_shadow_tests_model_status", "model_name", "status"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(200))
    version: Mapped[int] = mapped_column(Integer)
    champion_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="running")
    sample_rate: Mapped[float] = mapped_column(Float)
    max_requests: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ends_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    #: ``manual`` (an editor started it) or ``gate`` (training left a candidate waiting for it).
    origin: Mapped[str] = mapped_column(String(20), default="manual")
    #: Promote the version when the test passes (only tests the gate started with auto-promote).
    auto_promote: Mapped[bool] = mapped_column(Boolean, default=False)
    requests_sampled: Mapped[int] = mapped_column(Integer, default=0)
    rows_scored: Mapped[int] = mapped_column(Integer, default=0)
    dropped: Mapped[int] = mapped_column(Integer, default=0)
    errors: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_by: Mapped[str | None] = mapped_column(String(320), nullable=True)
    started_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    finished_by: Mapped[str | None] = mapped_column(String(320), nullable=True)
    #: ``manual``, ``budget``, ``time``, ``evidence``, ``promoted``, ``archived``.
    finish_reason: Mapped[str | None] = mapped_column(String(30), nullable=True)
    #: Numbers and verdict frozen when the test ended.
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)


class ShadowPrediction(Base):
    """The candidate's answer to one logged prediction of the champion (migration 0013)."""

    __tablename__ = "shadow_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    test_id: Mapped[int] = mapped_column(
        ForeignKey("shadow_tests.id", ondelete="CASCADE"), index=True
    )
    prediction_id: Mapped[str] = mapped_column(
        ForeignKey("predictions.id", ondelete="CASCADE"), index=True
    )
    champion_version: Mapped[int] = mapped_column(Integer)
    version: Mapped[int] = mapped_column(Integer)
    prediction: Mapped[str] = mapped_column(String(200))
    class_index: Mapped[int] = mapped_column(Integer)
    probabilities: Mapped[dict[str, float] | None] = mapped_column(JSON, nullable=True)
    agrees: Mapped[bool] = mapped_column(Boolean)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class ModelCardText(Base):
    """What editors write on a model's card (migration 0009); the facts come from elsewhere."""

    __tablename__ = "model_card_texts"

    model_name: Mapped[str] = mapped_column(String(200), primary_key=True)
    purpose: Mapped[str] = mapped_column(Text, default="")
    intended_use: Mapped[str] = mapped_column(Text, default="")
    limitations: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    updated_by: Mapped[str | None] = mapped_column(String(320), nullable=True)


class AISettings(Base):
    """The one AI connection of the workspace (migration 0010). Secrets are Fernet tokens."""

    __tablename__ = "ai_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    provider: Mapped[str] = mapped_column(String(40), default="")
    base_url: Mapped[str] = mapped_column(String(500), default="")
    model: Mapped[str] = mapped_column(String(200), default="")
    #: Encrypted API key (Claude, OpenAI, Gemini, OpenAI-compatible); never returned.
    api_key_encrypted: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: Last four characters of the key, for the masked hint.
    key_hint: Mapped[str] = mapped_column(String(8), default="")
    #: Encrypted ``service.json`` of a Google Cloud service account (Vertex AI); never returned.
    service_account_encrypted: Mapped[str | None] = mapped_column(Text, nullable=True)
    service_account_email: Mapped[str] = mapped_column(String(320), default="")
    vertex_project: Mapped[str] = mapped_column(String(200), default="")
    vertex_region: Mapped[str] = mapped_column(String(64), default="")
    #: Tokens (in + out) per calendar month (UTC); 0 means no limit.
    monthly_token_limit: Mapped[int] = mapped_column(Integer, default=0)
    #: Whether the assistant may read single prediction rows (inputs and outputs).
    allow_raw_rows: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    updated_by: Mapped[str | None] = mapped_column(String(320), nullable=True)


class AIUsage(Base):
    """Tokens used per calendar month (UTC) and part: ``insights``, ``assistant``, ``test``."""

    __tablename__ = "ai_usage"

    month: Mapped[str] = mapped_column(String(7), primary_key=True)
    feature: Mapped[str] = mapped_column(String(20), primary_key=True)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    requests: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class AIInsight(Base):
    """Cached AI notes for one scope (``overview``, ``model:<name>``, ``drift_report:<id>``)."""

    __tablename__ = "ai_insights"

    scope: Mapped[str] = mapped_column(String(300), primary_key=True)
    #: Hash of the facts, provider and model the notes were written from.
    fingerprint: Mapped[str] = mapped_column(String(64))
    notes: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    model: Mapped[str] = mapped_column(String(200), default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class AIConversation(Base):
    """One chat with the assistant; only its owner sees it."""

    __tablename__ = "ai_conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(200), default="New chat")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)

    messages: Mapped[list[AIMessage]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="AIMessage.id",
    )


class AIMessage(Base):
    """A question or an answer. ``sources`` are links to the data the answer used."""

    __tablename__ = "ai_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("ai_conversations.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(20))
    content: Mapped[str] = mapped_column(Text, default="")
    sources: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    tools: Mapped[list[str]] = mapped_column(JSON, default=list)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)

    conversation: Mapped[AIConversation] = relationship(back_populates="messages")


class WorkerHeartbeat(Base):
    """Liveness record written by each worker (spec addition, used by ``/system/health``)."""

    __tablename__ = "worker_heartbeats"

    worker_id: Mapped[str] = mapped_column(String(120), primary_key=True)
    hostname: Mapped[str] = mapped_column(String(255), default="")
    pid: Mapped[int] = mapped_column(Integer, default=0)
    started_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    last_seen_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)
    current_job_id: Mapped[int | None] = mapped_column(Integer, nullable=True)


__all__ = [
    "ALERT_KINDS",
    "DATASET_KINDS",
    "JOB_STATUSES",
    "JOB_TRIGGERS",
    "JOB_TYPES",
    "PREDICTION_SOURCES",
    "ROLES",
    "SEVERITIES",
    "SHADOW_STATUSES",
    "AIConversation",
    "AIInsight",
    "AIMessage",
    "AISettings",
    "AIUsage",
    "AccuracyCheck",
    "AlertChannel",
    "AlertDelivery",
    "ApiKey",
    "Base",
    "Dataset",
    "DriftReport",
    "Event",
    "Job",
    "MLModel",
    "ModelCardText",
    "Policy",
    "Prediction",
    "ShadowPrediction",
    "ShadowTest",
    "User",
    "WorkerHeartbeat",
]
