"""Batch predictions: upload a CSV, follow the job under ``/jobs``, download the result."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from driftwise.api.deps import CtxDep, Editor, SessionDep, predict_access, require_feature
from driftwise.api.routers.jobs import job_out
from driftwise.api.schemas.common import error_responses
from driftwise.api.schemas.jobs import Job
from driftwise.services import batch
from driftwise.services import models as model_service

router = APIRouter(
    prefix="/batch-predictions",
    tags=["predictions"],
    dependencies=[require_feature("batch_scoring")],
)


@router.post(
    "",
    response_model=Job,
    status_code=status.HTTP_201_CREATED,
    summary="Score a CSV",
    responses=error_responses(401, 403, 404, 409, 413, 422),
)
@predict_access
async def create_batch(
    principal: Editor,
    ctx: CtxDep,
    session: SessionDep,
    file: Annotated[UploadFile, File(description="CSV file with a column for every input.")],
    model_name: Annotated[str, Form()],
    version: Annotated[int | None, Form(ge=1, description="Default: the champion.")] = None,
) -> Job:
    """Queue a `batch_predict` job. Poll `GET /jobs/{id}`, then download the result.

    The result has the columns of the upload plus `prediction`, one `probability_<class>` per
    class, `model_version` and `error`. A row with an empty or invalid input keeps its place,
    without a prediction. The rows are not added to the prediction log.
    """
    content = await file.read(ctx.settings.max_upload_mb * 1024 * 1024 + 1)

    def create() -> Job:  # in the threadpool: checking a large file takes a while
        model = model_service.get_active_model(session, model_name)
        return job_out(
            batch.create(
                ctx,
                session,
                model,
                filename=file.filename or "upload.csv",
                content=content,
                version=version,
                trigger="api" if principal.via == "api_key" else "manual",
                actor=principal.email,
            )
        )

    return await run_in_threadpool(create)


@router.get(
    "/{job_id}/download",
    response_class=FileResponse,
    summary="Download the result",
    responses={
        **error_responses(401, 403, 404, 409),
        200: {"content": {"text/csv": {"schema": {"type": "string", "format": "binary"}}}},
    },
)
def download_batch(job_id: int, _: Editor, ctx: CtxDep, session: SessionDep) -> FileResponse:
    """The scored CSV. `409 result_not_ready` until the job succeeds, `404 result_expired` later.

    Text that a spreadsheet could run as a formula starts with an apostrophe.
    """
    path, filename = batch.result_file(ctx, session, job_id)
    return FileResponse(path, media_type="text/csv; charset=utf-8", filename=filename)
