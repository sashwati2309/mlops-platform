"""Datasets: upload, list, profile and preview."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from driftwise.api.deps import Admin, CtxDep, Editor, SessionDep, Viewer
from driftwise.api.schemas.common import error_responses
from driftwise.api.schemas.datasets import Dataset, DatasetDetail
from driftwise.services import datasets as dataset_service

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.get(
    "", response_model=list[Dataset], summary="List datasets", responses=error_responses(401)
)
def list_datasets(_: Viewer, session: SessionDep, model: str | None = None) -> list[Dataset]:
    return [Dataset.model_validate(d) for d in dataset_service.list_datasets(session, model=model)]


@router.post(
    "",
    response_model=Dataset,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a CSV",
    responses=error_responses(401, 403, 404, 422),
)
async def upload_dataset(
    principal: Editor,
    ctx: CtxDep,
    session: SessionDep,
    file: Annotated[UploadFile, File(description="CSV file with a header row.")],
    name: Annotated[str | None, Form()] = None,
    model_name: Annotated[str | None, Form(description="Validate against this model.")] = None,
    kind: Annotated[str, Form(pattern="^(reference|training|upload)$")] = "upload",
) -> Dataset:
    """Store a CSV under `DATA_DIR`, profile it and (with `model_name`) validate it.

    A mismatch with the model schema returns 422 `schema_mismatch` listing the missing and
    non-numeric columns.
    """
    limit = ctx.settings.max_upload_mb * 1024 * 1024
    content = await file.read(limit + 1)
    # Parsing, profiling and storing a CSV of up to MAX_UPLOAD_MB is CPU and disk bound (seconds
    # for a large file). Run it in the threadpool so the event loop keeps answering other
    # requests (health probes, predictions) meanwhile; this handler stays async only to await the
    # multipart body, whose size BodySizeLimitMiddleware has already capped.
    dataset = await run_in_threadpool(
        dataset_service.create_from_upload,
        ctx,
        session,
        filename=file.filename or "upload.csv",
        content=content,
        name=name,
        model_name=model_name or None,
        kind=kind,
        actor=principal.email,
    )
    return Dataset.model_validate(dataset)


@router.get(
    "/{dataset_id}",
    response_model=DatasetDetail,
    summary="Dataset detail",
    responses=error_responses(401, 404),
)
def get_dataset(dataset_id: int, _: Viewer, ctx: CtxDep, session: SessionDep) -> DatasetDetail:
    """Metadata, per-column profile and the first 50 rows."""
    dataset = dataset_service.get_dataset(session, dataset_id)
    preview = dataset_service.preview(ctx, dataset)
    return DatasetDetail.model_validate(
        {
            **Dataset.model_validate(dataset).model_dump(),
            "profile": dataset.profile,
            "preview": preview,
        }
    )


@router.delete(
    "/{dataset_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a dataset",
    responses=error_responses(401, 403, 404, 409),
)
def delete_dataset(dataset_id: int, principal: Admin, ctx: CtxDep, session: SessionDep) -> None:
    """Remove a dataset and its file from `DATA_DIR` (admin).

    A dataset that is a model's current reference cannot be deleted (`409 dataset_in_use`, with
    the models in `details.models`); set another reference first. Emits `dataset.deleted`.
    """
    dataset_service.delete_dataset(ctx, session, dataset_id, actor=principal.email)
