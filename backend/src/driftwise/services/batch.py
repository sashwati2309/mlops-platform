"""Batch predictions: score a CSV in a background job and offer the result for download.

Files live under ``DATA_DIR/batch`` with random names: ``<id>.csv`` is the upload, removed as soon
as its job ends; ``<id>-result.csv`` is the answer. Everything in the folder is deleted after
``BATCH_RETENTION_DAYS`` (:func:`remove_expired`).

Rows are read, scored and written in chunks, so memory does not grow with the file. They do not go
into the prediction log: a batch is often old or trial data, and would distort the drift checks and
live accuracy that are computed from the log.
"""

from __future__ import annotations

import csv
import io
import logging
import re
import uuid
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime, timedelta
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import numpy as np
import pandas as pd

from driftwise.db.base import utcnow
from driftwise.errors import ConflictError, NotFoundError, ValidationFailedError
from driftwise.services import datasets as dataset_service
from driftwise.services import jobs as job_service
from driftwise.services.models import get_registry_version, schema_of
from driftwise.services.serving import classify_feature_value

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from driftwise.db.models import Job, MLModel
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

JOB_TYPE = "batch_predict"
CHUNK_ROWS = 5_000
#: Inputs named in the ``error`` cell of a row; the rest are counted.
MAX_NAMED_INPUTS = 5
_PROBLEMS = {
    "null": "is empty",
    "non_numeric": "is not a number",
    "non_finite": "is not finite",
    "out_of_range": "is out of range",
}
_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
#: What makes a spreadsheet read a cell as a formula, also in its full-width form.
_FORMULA_START = ("=", "+", "-", "@", "＝", "＋", "－", "＠")  # noqa: RUF001


def safe_cell(text: str) -> str:
    """``text`` with a leading apostrophe if a spreadsheet could run it as a formula.

    Plain numbers such as ``-1.5`` stay as they are.
    """
    start = text.lstrip()
    if text.startswith(("\t", "\r", "\n")) or start.startswith(_FORMULA_START):
        return text if _NUMBER.fullmatch(text.strip()) else f"'{text}"
    return text


# --------------------------------------------------------------------------- upload
def _read_rows(stream: TextIO) -> Iterator[list[str]]:
    """The header, then every row that is not blank. All rows have as many cells as the header."""
    reader = csv.reader(stream, strict=True)
    try:
        header = [name.strip() for name in next(reader, [])]
        yield header
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValidationFailedError(
                    f"Line {reader.line_num} has {len(row)} cells, the header has {len(header)}",
                    code="invalid_csv",
                )
            yield row
    except (csv.Error, UnicodeDecodeError) as exc:
        raise ValidationFailedError(
            f"Could not parse the file as CSV: {exc}", code="invalid_csv"
        ) from exc


def _count_rows(content: bytes, features: list[str]) -> int:
    """Check the whole file before it is queued and return its number of data rows."""
    rows = _read_rows(io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig", newline=""))
    header = next(rows)
    if len(header) > dataset_service.MAX_COLUMNS:
        raise ValidationFailedError(
            f"At most {dataset_service.MAX_COLUMNS} columns are supported", code="invalid_csv"
        )
    missing = [name for name in features if name not in header]
    if missing:
        raise ValidationFailedError(
            f"The CSV does not match the model schema: missing columns: {', '.join(missing)}",
            code="schema_mismatch",
            details={"missing": missing, "non_numeric": [], "expected_columns": features},
        )
    count = 0
    for _ in rows:
        count += 1
        if count > dataset_service.MAX_ROWS:
            raise ValidationFailedError(
                f"At most {dataset_service.MAX_ROWS:,} rows are supported per upload",
                code="too_many_rows",
            )
    if count == 0:
        raise ValidationFailedError("The CSV has no data rows", code="empty_file")
    return count


def _folder(ctx: AppContext) -> Path:
    return ctx.settings.data_dir / "batch"


def _paths(ctx: AppContext, job_params: dict[str, Any]) -> tuple[Path, Path]:
    file_id = uuid.UUID(str(job_params["file"]))
    return _folder(ctx) / f"{file_id}.csv", _folder(ctx) / f"{file_id}-result.csv"


def create(
    ctx: AppContext,
    session: Session,
    model: MLModel,
    *,
    filename: str,
    content: bytes,
    version: int | None,
    trigger: str,
    actor: str | None,
) -> Job:
    """Check and store an uploaded CSV and queue its job.

    The version is fixed now: a promotion while the job waits does not change what was asked for.
    """
    if version is None:
        version = ctx.serving.get(model.name).version  # 409 no_champion
    else:
        get_registry_version(ctx, model.name, version)
    basename = dataset_service.check_file(ctx, filename, content)
    n_rows = _count_rows(content, schema_of(model).feature_names)
    params = {
        "file": str(uuid.uuid4()),
        "filename": basename[-200:],
        "n_rows": n_rows,
        "version": version,
    }
    source, _ = _paths(ctx, params)
    source.parent.mkdir(parents=True, exist_ok=True)
    try:
        source.write_bytes(content)
        return job_service.enqueue(
            session,
            JOB_TYPE,
            model_name=model.name,
            params=params,
            trigger=trigger,
            created_by=actor,
        )
    except BaseException:
        session.rollback()
        dataset_service.remove_file(source)
        raise


# --------------------------------------------------------------------------- job
def _describe(problems: list[tuple[str, str]]) -> str:
    named = [f"{name} {_PROBLEMS[kind]}" for name, kind in problems[:MAX_NAMED_INPUTS]]
    if len(problems) > MAX_NAMED_INPUTS:
        named.append(f"and {len(problems) - MAX_NAMED_INPUTS} more")
    return ", ".join(named)


def _new_columns(header: list[str], class_names: Sequence[str]) -> list[str]:
    """Names of the added columns, numbered where the upload already has such a column."""
    names: list[str] = []
    for wanted in [
        "prediction",
        *(f"probability_{c}" for c in class_names),
        "model_version",
        "error",
    ]:
        name, n = wanted, 2
        while name in header or name in names:
            name, n = f"{wanted}_{n}", n + 1
        names.append(name)
    return names


def run(
    ctx: AppContext,
    model: MLModel,
    params: dict[str, Any],
    *,
    progress: Callable[[float], None],
    log: Callable[[str], None],
) -> dict[str, Any]:
    """Score the file of one job. The result appears only when it is complete."""
    source, target = _paths(ctx, params)
    partial = target.with_suffix(".part")
    if not source.exists():
        raise NotFoundError("The uploaded file is gone; upload it again", code="result_expired")
    try:
        n_failed = _score(ctx, model, params, source, partial, progress=progress, log=log)
        partial.replace(target)
    finally:
        dataset_service.remove_file(source)
        dataset_service.remove_file(partial)
    n_rows = int(params["n_rows"])
    log(f"Scored {n_rows - n_failed} of {n_rows} rows")
    return {
        "model_version": int(params["version"]),
        "n_rows": n_rows,
        "n_failed": n_failed,
        "expires_at": (utcnow() + _retention(ctx)).isoformat(),
    }


def _score(
    ctx: AppContext,
    model: MLModel,
    params: dict[str, Any],
    source: Path,
    partial: Path,
    *,
    progress: Callable[[float], None],
    log: Callable[[str], None],
) -> int:
    """Write the result to ``partial`` and return how many rows could not be scored."""
    from driftwise.core.evaluation import predict_proba_full

    schema = schema_of(model)
    names, classes = schema.feature_names, schema.class_names
    n_rows = int(params["n_rows"])
    version, estimator = ctx.serving.load_version(model.name, int(params["version"]))
    log(f"Scoring {n_rows} rows with version {version}")
    done = n_failed = 0
    first_error = ""
    with (
        source.open(encoding="utf-8-sig", newline="") as reader,
        partial.open("w", encoding="utf-8", newline="") as out,
    ):
        rows = _read_rows(reader)
        header = next(rows)
        positions = [header.index(name) for name in names]
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow([safe_cell(c) for c in header + _new_columns(header, classes)])
        while chunk := list(islice(rows, CHUNK_ROWS)):
            values = np.zeros((len(chunk), len(names)))
            errors = [""] * len(chunk)
            for r, row in enumerate(chunk):
                problems = []
                for c, position in enumerate(positions):
                    kind, values[r, c] = classify_feature_value(row[position])
                    if kind:
                        problems.append((names[c], kind))
                if problems:
                    errors[r] = _describe(problems)
            usable = [r for r, error in enumerate(errors) if not error]
            scored: dict[int, tuple[str, np.ndarray]] = {}
            if usable:
                frame = pd.DataFrame(values[usable], columns=names)
                proba = predict_proba_full(estimator, frame, len(classes))
                best = [safe_cell(classes[int(i)]) for i in proba.argmax(axis=1)]
                scored = dict(zip(usable, zip(best, proba, strict=True), strict=True))
            for r, row in enumerate(chunk):
                added: list[Any] = [""] * (len(classes) + 1)
                if r in scored:
                    prediction, probabilities = scored[r]
                    added = [prediction, *(round(float(p), 6) for p in probabilities)]
                writer.writerow(
                    [*map(safe_cell, row), *added, version if r in scored else "", errors[r]]
                )
            first_error = first_error or next(filter(None, errors), "")
            n_failed += len(chunk) - len(usable)
            done += len(chunk)
            progress(min(0.99, done / n_rows))  # stops here when the job is cancelled
    if n_failed == done:
        raise ValidationFailedError(f"No row could be scored. First problem: {first_error}")
    return n_failed


# --------------------------------------------------------------------------- result
def result_file(ctx: AppContext, session: Session, job_id: int) -> tuple[Path, str]:
    """Path and download name of a finished job's result."""
    job = job_service.get_job(session, job_id)
    if job.type != JOB_TYPE:
        raise NotFoundError(f"Job {job_id} is not a batch prediction")
    if job.status != "succeeded":
        raise ConflictError(
            f"Job {job_id} has no result (it is {job.status})",
            code="result_not_ready",
            details={"status": job.status},
        )
    _, target = _paths(ctx, job.params)
    if not target.exists():
        raise NotFoundError(
            f"The result was deleted after {ctx.settings.batch_retention_days} days",
            code="result_expired",
        )
    return target, f"{Path(job.params['filename']).stem}-predictions.csv"


def _retention(ctx: AppContext) -> timedelta:
    return timedelta(days=ctx.settings.batch_retention_days)


def remove_expired(ctx: AppContext) -> int:
    """Delete batch files older than the retention time, whatever became of their jobs."""
    cutoff = utcnow() - _retention(ctx)
    removed = 0
    for path in _folder(ctx).glob("*"):
        try:
            expired = datetime.fromtimestamp(path.stat().st_mtime, UTC) < cutoff
        except OSError:  # its job finished just now
            continue
        if expired:
            dataset_service.remove_file(path)
            removed += 1
    if removed:
        logger.info("Removed %d expired batch file(s)", removed)
    return removed
