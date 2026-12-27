"""The demo story: simulated drift, a drift check and the normal retrain (X-05)."""

from __future__ import annotations

from fastapi import APIRouter, status

from driftwise.api.deps import CtxDep, Editor, SessionDep, Viewer, require_feature
from driftwise.api.schemas.common import error_responses
from driftwise.api.schemas.demo import DemoStory, DemoStoryCreate
from driftwise.services import demo_story
from driftwise.services import models as model_service

router = APIRouter(
    prefix="/models/{name}/demo-story",
    tags=["monitoring"],
    dependencies=[require_feature("simulate_drift")],
)


@router.post(
    "",
    response_model=DemoStory,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Simulate drift",
    responses=error_responses(401, 403, 404, 409, 422, 429),
)
def start_story(
    name: str, body: DemoStoryCreate, principal: Editor, ctx: CtxDep, session: SessionDep
) -> DemoStory:
    """Send made-up drifted traffic, check it for drift and let the normal loop retrain.

    For demonstrations: the traffic is simulated and marked so (prediction source `simulator`,
    `simulated` on the drift report and its events). The retrain and its version are real.
    `409 demo_story_running` while one runs for this model; `429 demo_story_cooldown` with
    `Retry-After` within `DRIFTWISE_DEMO_STORY_COOLDOWN_SECONDS` of the last one.
    """
    model = model_service.get_model(session, name)
    job = demo_story.start(
        ctx,
        session,
        model,
        n=body.n,
        drift=body.drift,
        drift_features=body.drift_features,
        retrain=body.retrain,
        seed=body.seed,
        actor=principal.email,
        trigger="api" if principal.via == "api_key" else "manual",
    )
    return DemoStory.model_validate(demo_story.view(ctx, session, job))


@router.get(
    "",
    response_model=DemoStory | None,
    summary="The latest demo story",
    responses=error_responses(401, 403, 404),
)
def latest_story(name: str, _: Viewer, ctx: CtxDep, session: SessionDep) -> DemoStory | None:
    """Its four steps: traffic, drift check, retrain and approval gate. Poll while it runs.

    `null` when none has run for this model yet (`404` only for an unknown model).
    """
    model = model_service.get_model(session, name)
    story = demo_story.latest(session, model.name)
    return None if story is None else DemoStory.model_validate(demo_story.view(ctx, session, story))
