"""Online predictions, the prediction log, ground-truth feedback and traffic series."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Request

from driftwise.api.deps import CtxDep, Editor, SessionDep, Viewer, predict_access, require_feature
from driftwise.api.schemas.common import Page, error_responses
from driftwise.api.schemas.predictions import (
    BulkFeedbackRequest,
    BulkFeedbackResponse,
    ExplainRequest,
    Explanation,
    FeedbackRequest,
    PerformancePoint,
    PredictionItem,
    PredictRequest,
    PredictResponse,
    TrafficPoint,
)
from driftwise.api.schemas.predictions import Prediction as PredictionOut
from driftwise.services import explanations as explanation_service
from driftwise.services import models as model_service
from driftwise.services import predictions as prediction_service

router = APIRouter(tags=["predictions"])


@router.post(
    "/models/{name}/predict",
    response_model=PredictResponse,
    summary="Predict with the champion",
    responses=error_responses(401, 403, 404, 409, 422),
)
@predict_access
def predict(
    name: str,
    body: PredictRequest,
    request: Request,
    principal: Editor,
    ctx: CtxDep,
    session: SessionDep,
    source: Annotated[
        str | None, Query(pattern="^(api|ui)$", description="Caller type for analytics")
    ] = None,
) -> PredictResponse:
    """Score one or more rows with the current champion and log every prediction.

    Returns 409 `no_champion` until a version has been promoted, 409 `model_archived` for an
    archived model and 422 `schema_error` listing
    missing or non-numeric fields.
    """
    model = model_service.get_active_model(session, name)
    outcome = ctx.serving.predict(
        session,
        model,
        body.instances,
        source=source or ("api" if principal.via == "api_key" else "ui"),
        request_id=getattr(request.state, "request_id", None),
    )
    return PredictResponse(
        model_name=outcome.model_name,
        model_version=outcome.model_version,
        latency_ms=outcome.latency_ms,
        predictions=[
            PredictionItem(
                id=row.id,
                prediction=row.prediction,
                class_index=row.class_index,
                probabilities=row.probabilities if body.return_probabilities else None,
            )
            for row in outcome.rows
        ],
    )


@router.post(
    "/models/{name}/explain",
    response_model=Explanation,
    summary="Explain one prediction",
    dependencies=[require_feature("explanations")],
    responses=error_responses(401, 403, 404, 409, 422),
)
@predict_access
def explain(
    name: str, body: ExplainRequest, _: Editor, ctx: CtxDep, session: SessionDep
) -> Explanation:
    """How far each input moved the probability of the predicted class (sampled Shapley values).

    The comparison is with rows of the model's reference dataset. The same request always gives
    the same answer, and nothing is written to the prediction log.
    """
    model = model_service.get_active_model(session, name)
    return Explanation(
        **explanation_service.explain(ctx, session, model, body.instance, body.version)
    )


@router.get(
    "/models/{name}/predictions",
    response_model=Page[PredictionOut],
    summary="Prediction log",
    responses=error_responses(401, 404),
)
def list_predictions(
    name: str,
    _: Viewer,
    session: SessionDep,
    labeled: bool | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[PredictionOut]:
    model = model_service.get_model(session, name)
    rows, total = prediction_service.list_predictions(
        session, model.name, labeled=labeled, limit=limit, offset=offset
    )
    return Page[PredictionOut](
        items=[PredictionOut.model_validate(prediction_service.prediction_dict(r)) for r in rows],
        total=total,
    )


@router.post(
    "/predictions/{prediction_id}/feedback",
    response_model=PredictionOut,
    summary="Label one prediction",
    responses=error_responses(401, 403, 404, 422),
)
@predict_access
def feedback(
    prediction_id: str, body: FeedbackRequest, _: Editor, session: SessionDep
) -> PredictionOut:
    """Attach the ground-truth label (class name or index) to a logged prediction."""

    def schema_for(model_name: str):  # type: ignore[no-untyped-def]
        return model_service.schema_of(model_service.get_model(session, model_name))

    row = prediction_service.label_prediction(session, prediction_id, body.label, schema_for)
    return PredictionOut.model_validate(prediction_service.prediction_dict(row))


@router.post(
    "/models/{name}/feedback",
    response_model=BulkFeedbackResponse,
    summary="Label many predictions",
    responses=error_responses(401, 403, 404, 422),
)
@predict_access
def bulk_feedback(
    name: str, body: BulkFeedbackRequest, _: Editor, session: SessionDep
) -> BulkFeedbackResponse:
    model = model_service.get_model(session, name)
    updated = prediction_service.bulk_feedback(
        session,
        model.name,
        model_service.schema_of(model),
        [(item.prediction_id, item.label) for item in body.items],
    )
    return BulkFeedbackResponse(updated=updated)


@router.get(
    "/models/{name}/traffic",
    response_model=list[TrafficPoint],
    summary="Traffic and latency series",
    responses=error_responses(401, 404, 422),
)
def traffic(
    name: str,
    _: Viewer,
    session: SessionDep,
    hours: Annotated[int, Query(ge=1, le=2160)] = 24,
    bucket_minutes: Annotated[int, Query(ge=1, le=1440)] = 60,
) -> list[TrafficPoint]:
    """Requests, mean/p95 latency and predicted-class counts per bucket (empty buckets included)."""
    model = model_service.get_model(session, name)
    series = prediction_service.traffic(
        session, model_name=model.name, hours=hours, bucket_minutes=bucket_minutes
    )
    return [TrafficPoint.model_validate(p) for p in series]


@router.get(
    "/models/{name}/performance",
    response_model=list[PerformancePoint],
    summary="Daily live accuracy",
    responses=error_responses(401, 404, 422),
)
def performance(
    name: str,
    _: Viewer,
    session: SessionDep,
    days: Annotated[int, Query(ge=1, le=365)] = 14,
) -> list[PerformancePoint]:
    """Accuracy of labelled predictions per day (by prediction time)."""
    model = model_service.get_model(session, name)
    return [
        PerformancePoint.model_validate(p)
        for p in prediction_service.performance(session, model.name, days=days)
    ]
