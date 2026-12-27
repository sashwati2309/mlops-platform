"""Datasets: CSV uploads, profiles, previews and model reference data.

Files live under ``DATA_DIR`` with unique, generated names (``uploads/<uuid>.csv`` and
``reference/<model>-<timestamp>.csv``) so nothing is ever overwritten: a model's reference data only
changes when someone explicitly points the model at another dataset.
"""

from __future__ import annotations

import csv
import io
import logging
import re
import uuid
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from driftwise.db.base import utcnow
from driftwise.db.models import DATASET_KINDS, Dataset, MLModel
from driftwise.errors import ConflictError, NotFoundError, ValidationFailedError
from driftwise.services import events

if TYPE_CHECKING:
    from driftwise.core.schema import DatasetSchema
    from driftwise.services.context import AppContext

logger = logging.getLogger(__name__)

PREVIEW_ROWS = 50
#: A reference must be able to train a model and anchor drift statistics: at least this many
#: complete rows (all features present) ...
MIN_REFERENCE_ROWS = 20
#: ... and at least two classes, each with this many complete rows (a stratified split needs two).
MIN_ROWS_PER_CLASS = 2
MAX_COLUMNS = 500
#: Largest number of data rows accepted in one upload (memory guard; ~10x the demo traffic).
MAX_ROWS = 1_000_000
#: Accepted file name extensions ("" = no extension). Content is always parsed as CSV.
ALLOWED_EXTENSIONS = frozenset({".csv", ".txt", ""})
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


def _safe_stem(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.") or "dataset"
    return stem[:60]


def upload_basename(filename: str | None) -> str:
    """The bare file name of an uploaded file, whatever OS the browser runs on.

    Browsers may send a full client path (old Edge/IE send ``C:\\Users\\me\\data.csv``).
    ``PureWindowsPath`` splits on both ``\\`` and ``/``, so no directory part survives.
    """
    name = PureWindowsPath(filename or "").name
    return _CONTROL_CHARS.sub("", name).strip() or "upload.csv"


def _relative(ctx: AppContext, path: Path) -> str:
    """Store paths relative to ``DATA_DIR`` so the data directory can move (or be a volume)."""
    try:
        return path.relative_to(ctx.settings.data_dir).as_posix()
    except ValueError:
        return str(path)


def dataset_path(ctx: AppContext, dataset: Dataset) -> Path:
    path = Path(dataset.path)
    return path if path.is_absolute() else ctx.settings.data_dir / path


def get_dataset(session: Session, dataset_id: int) -> Dataset:
    dataset = session.get(Dataset, dataset_id)
    if dataset is None:
        raise NotFoundError(f"Dataset {dataset_id} not found")
    return dataset


def list_datasets(session: Session, *, model: str | None = None) -> list[Dataset]:
    query = select(Dataset).order_by(Dataset.created_at.desc(), Dataset.id.desc())
    if model:
        query = query.where(Dataset.model_name == model)
    return list(session.scalars(query).all())


def existing_path(ctx: AppContext, dataset: Dataset) -> Path:
    path = dataset_path(ctx, dataset)
    if not path.exists():
        raise NotFoundError(
            f"The file for dataset {dataset.id} is missing from DATA_DIR",
            code="dataset_file_missing",
        )
    return path


def read_frame(ctx: AppContext, dataset: Dataset) -> pd.DataFrame:
    return pd.read_csv(existing_path(ctx, dataset), encoding="utf-8")


def preview(ctx: AppContext, dataset: Dataset, n: int = PREVIEW_ROWS) -> list[dict[str, Any]]:
    """First ``n`` rows as JSON-safe records (NaN → null)."""
    frame = pd.read_csv(dataset_path(ctx, dataset), nrows=n, encoding="utf-8")
    frame = frame.astype(object).where(pd.notna(frame), None)
    return [
        {str(k): (v.item() if isinstance(v, np.generic) else v) for k, v in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _write_frame(ctx: AppContext, frame: pd.DataFrame, subdir: str, stem: str) -> Path:
    folder = ctx.settings.data_dir / subdir
    folder.mkdir(parents=True, exist_ok=True)
    stamp = utcnow().strftime("%Y%m%dT%H%M%S")
    path = folder / f"{_safe_stem(stem)}-{stamp}-{uuid.uuid4().hex[:8]}.csv"
    # UTF-8 without BOM and LF line endings, so stored files are byte-identical on every OS
    # (pandas would otherwise use os.linesep, i.e. CRLF on Windows).
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path


def _schema_for_profile(frame: pd.DataFrame, schema: DatasetSchema | None) -> DatasetSchema | None:
    """Use the model schema when known; otherwise describe every numeric column."""
    from driftwise.core.schema import DatasetSchema, FeatureSpec

    if schema is not None:
        return schema
    numeric = [
        str(c)
        for c in frame.columns
        if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])
    ]
    if not numeric:
        return None
    # A placeholder target that is not a column keeps ``profile`` from computing class counts.
    return DatasetSchema(
        features=tuple(FeatureSpec(name=c) for c in numeric),
        target="__no_target__",
        class_names=("a", "b"),
    )


def profile_frame(frame: pd.DataFrame, schema: DatasetSchema | None) -> dict[str, Any] | None:
    from driftwise.core.datasets import profile

    effective = _schema_for_profile(frame, schema)
    if effective is None:
        return {"n_rows": len(frame), "n_cols": int(frame.shape[1]), "features": {}, "target": None}
    result = profile(frame, effective)
    if schema is None:
        result["target"] = None
    return result


def _validate_against(frame: pd.DataFrame, schema: DatasetSchema, *, require_target: bool) -> None:
    from driftwise.core.schema import SchemaError

    try:
        schema.validate_frame(frame, require_target=require_target)
        if require_target:
            schema.encode_labels(frame[schema.target].dropna().tolist())
    except SchemaError as exc:
        raise ValidationFailedError(
            f"The CSV does not match the model schema: {exc}",
            code="schema_mismatch",
            details={**exc.to_dict(), "expected_columns": schema.feature_names},
        ) from exc


def check_reference(frame: pd.DataFrame, schema: DatasetSchema) -> None:
    """Refuse a reference that cannot train a model or anchor drift checks (422).

    ``frame`` must already match the schema (:func:`_validate_against`). Problems are collected,
    not raised one by one, so a single answer explains everything that is wrong:

    * ``too_few_rows`` — fewer than :data:`MIN_REFERENCE_ROWS` complete rows;
    * ``single_class`` — the target is constant (fewer than two classes);
    * ``rare_classes`` — a present class has fewer than :data:`MIN_ROWS_PER_CLASS` rows;
    * ``empty_features`` — a feature column with no values at all;
    * ``non_finite_values`` — infinite values;
    * ``out_of_range_values`` — magnitudes beyond float32, which models cannot score.
    """
    from driftwise.core.schema import MAX_FEATURE_MAGNITUDE

    validated = schema.validate_frame(frame, require_target=True)
    features = validated[schema.feature_names]
    values = features.to_numpy(dtype=np.float64)
    empty = [c for c in schema.feature_names if bool(features[c].isna().all())]
    non_finite = [c for c in schema.feature_names if bool(np.isinf(features[c]).any())]
    with np.errstate(invalid="ignore"):
        too_big = np.isfinite(values) & (np.abs(values) > MAX_FEATURE_MAGNITUDE)
    flags = too_big.any(axis=0)
    out_of_range = [c for c, flag in zip(schema.feature_names, flags, strict=True) if flag]
    usable = validated.dropna(subset=schema.feature_names)
    counts = usable[schema.target].value_counts()
    class_counts = {
        schema.class_names[int(i)]: int(n)
        for i, n in zip(counts.index.tolist(), counts.tolist(), strict=True)
    }
    rare = sorted(name for name, n in class_counts.items() if n < MIN_ROWS_PER_CLASS)

    problems: list[tuple[str, str]] = []
    if empty:
        problems.append(("empty_features", f"features with no values: {', '.join(empty)}"))
    if non_finite:
        problems.append(("non_finite_values", f"infinite values in: {', '.join(non_finite)}"))
    if out_of_range:
        problems.append(
            ("out_of_range_values", f"values beyond ±3.4e38 in: {', '.join(out_of_range)}")
        )
    if len(usable) < MIN_REFERENCE_ROWS:
        problems.append(
            (
                "too_few_rows",
                f"{len(usable)} complete rows (at least {MIN_REFERENCE_ROWS} are needed)",
            )
        )
    if len(class_counts) < 2:
        problems.append(("single_class", "the target has fewer than two classes"))
    elif rare:
        problems.append(
            (
                "rare_classes",
                f"classes with fewer than {MIN_ROWS_PER_CLASS} rows: {', '.join(rare)}",
            )
        )
    if problems:
        raise _invalid_reference(
            problems,
            n_rows=len(validated),
            n_complete_rows=len(usable),
            class_counts=class_counts,
            rare_classes=rare,
            empty_features=empty,
            non_finite_features=non_finite,
            out_of_range_features=out_of_range,
        )


def _invalid_reference(
    problems: list[tuple[str, str]],
    *,
    n_rows: int,
    n_complete_rows: int,
    class_counts: dict[str, int],
    rare_classes: list[str] | None = None,
    empty_features: list[str] | None = None,
    non_finite_features: list[str] | None = None,
    out_of_range_features: list[str] | None = None,
) -> ValidationFailedError:
    """The ``invalid_reference`` error: every problem code plus the numbers behind them."""
    return ValidationFailedError(
        "This dataset cannot be a reference: " + "; ".join(text for _, text in problems),
        code="invalid_reference",
        details={
            "problems": [code for code, _ in problems],
            "n_rows": n_rows,
            "n_complete_rows": n_complete_rows,
            "min_rows": MIN_REFERENCE_ROWS,
            "min_rows_per_class": MIN_ROWS_PER_CLASS,
            "class_counts": class_counts,
            "rare_classes": rare_classes or [],
            "empty_features": empty_features or [],
            "non_finite_features": non_finite_features or [],
            "out_of_range_features": out_of_range_features or [],
        },
    )


def _check_target_has_classes(frame: pd.DataFrame, target: str) -> None:
    """Before a schema is inferred: a constant (or empty) target cannot define classes."""
    from driftwise.core.schema import canonical_label

    if target not in frame.columns:
        return  # reported as a missing column by schema inference
    labels = frame[target].dropna()
    counts = labels.map(lambda v: canonical_label(v) or str(v)).value_counts()
    if len(counts) >= 2:
        return
    problems: list[tuple[str, str]] = []
    if len(frame) < MIN_REFERENCE_ROWS:
        problems.append(
            ("too_few_rows", f"{len(frame)} rows (at least {MIN_REFERENCE_ROWS} are needed)")
        )
    problems.append(("single_class", "the target has fewer than two classes"))
    raise _invalid_reference(
        problems,
        n_rows=len(frame),
        n_complete_rows=len(labels),
        class_counts={str(k): int(v) for k, v in counts.items()},
    )


def check_file(ctx: AppContext, filename: str, content: bytes) -> str:
    """Checks for every uploaded CSV, before it is parsed. Returns the bare file name."""
    basename = upload_basename(filename)
    extension = Path(basename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValidationFailedError(
            f"Only CSV files can be uploaded (got '{extension}')",
            code="unsupported_file_type",
            details={"allowed": sorted(e for e in ALLOWED_EXTENSIONS if e)},
        )
    limit = ctx.settings.max_upload_mb * 1024 * 1024
    if len(content) > limit:
        raise ValidationFailedError(
            f"File is larger than {ctx.settings.max_upload_mb} MB", code="file_too_large"
        )
    if not content.strip():
        raise ValidationFailedError("The uploaded file is empty", code="empty_file")
    if b"\x00" in content[:65536]:
        raise ValidationFailedError(
            "The file looks binary, not like a CSV text file", code="invalid_csv"
        )
    _check_header(content)
    return basename


def create_from_upload(
    ctx: AppContext,
    session: Session,
    *,
    filename: str,
    content: bytes,
    name: str | None,
    model_name: str | None,
    kind: str = "upload",
    actor: str | None,
) -> Dataset:
    """Validate, store and profile an uploaded CSV."""
    from driftwise.services.models import get_model, schema_of

    if kind not in DATASET_KINDS:
        raise ValidationFailedError(
            f"Unknown dataset kind '{kind}'",
            code="invalid_kind",
            details={"allowed": DATASET_KINDS},
        )
    stem = Path(check_file(ctx, filename, content)).stem
    try:
        # utf-8-sig drops the byte-order mark Excel on Windows writes before the first header.
        frame = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig", nrows=MAX_ROWS + 1)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise ValidationFailedError(
            f"Could not parse the file as CSV: {exc}", code="invalid_csv"
        ) from exc
    if frame.empty or frame.shape[1] == 0:
        raise ValidationFailedError("The CSV has no data rows", code="empty_file")
    if len(frame) > MAX_ROWS:
        raise ValidationFailedError(
            f"At most {MAX_ROWS:,} rows are supported per upload", code="too_many_rows"
        )
    if frame.shape[1] > MAX_COLUMNS:
        raise ValidationFailedError(
            f"At most {MAX_COLUMNS} columns are supported", code="invalid_csv"
        )
    frame.columns = [str(c).strip() for c in frame.columns]

    schema: DatasetSchema | None = None
    if model_name:
        model = get_model(session, model_name)
        schema = schema_of(model)
        _validate_against(frame, schema, require_target=kind in ("reference", "training"))

    profile = profile_frame(frame, schema)  # before anything touches the disk
    clean_name = _CONTROL_CHARS.sub("", name or "").strip() or stem
    path = _write_frame(ctx, frame, "uploads", stem)
    try:
        dataset = Dataset(
            name=clean_name[:200] or "dataset",
            model_name=model_name,
            kind=kind,
            path=_relative(ctx, path),
            n_rows=len(frame),
            n_cols=int(frame.shape[1]),
            columns=[str(c) for c in frame.columns],
            profile=profile,
            created_by=actor,
        )
        session.add(dataset)
        session.flush()
        events.emit(
            session,
            "dataset.uploaded",
            f"Dataset '{dataset.name}' uploaded",
            message=f"{dataset.n_rows} rows x {dataset.n_cols} columns",
            model_name=model_name,
            payload={"dataset_id": dataset.id, "kind": kind},
            actor=actor,
            commit=False,
        )
        session.commit()
    except BaseException:
        # No row, no file: a failed upload never leaves an orphan under DATA_DIR.
        session.rollback()
        remove_file(path)
        raise
    return dataset


def remove_file(path: Path) -> None:
    """Delete a stored file, ignoring one that is already gone (logged, never raised)."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove %s", path, exc_info=True)


def _check_header(content: bytes) -> None:
    """Reject duplicate column names before pandas silently renames them (``a``, ``a.1``)."""
    head = content[:65536].decode("utf-8-sig", errors="replace")
    try:
        header = next(csv.reader(io.StringIO(head)), [])
    except csv.Error:
        return  # pandas reports malformed CSV with a better message
    names = [str(c).strip() for c in header]
    duplicates = sorted({n for n in names if n and names.count(n) > 1})
    if duplicates:
        raise ValidationFailedError(
            f"Column names must be unique; repeated: {', '.join(duplicates)}",
            code="duplicate_columns",
            details={"columns": duplicates},
        )


def materialize_builtin_reference(
    ctx: AppContext, session: Session, *, model_name: str, builtin: str, actor: str | None
) -> tuple[Dataset, DatasetSchema]:
    """Write the built-in dataset's training split as the model's own reference CSV."""
    from driftwise.core.datasets import load_builtin, split

    frame, schema = load_builtin(builtin)
    train_df, _ = split(frame, schema)
    path = _write_frame(ctx, train_df, "reference", model_name)
    dataset = Dataset(
        name=f"{model_name} reference ({builtin})",
        model_name=model_name,
        kind="reference",
        path=_relative(ctx, path),
        n_rows=len(train_df),
        n_cols=int(train_df.shape[1]),
        columns=[str(c) for c in train_df.columns],
        profile=profile_frame(train_df, schema),
        created_by=actor,
    )
    session.add(dataset)
    session.flush()
    return dataset, schema


def reference_from_upload(
    ctx: AppContext,
    session: Session,
    *,
    model_name: str,
    dataset_ref: str,
    target: str | None,
    actor: str | None,
) -> tuple[Dataset, DatasetSchema]:
    """Infer a schema from an uploaded dataset and snapshot it as the model's reference."""
    from driftwise.core.datasets import infer_schema
    from driftwise.core.schema import SchemaError

    try:
        dataset_id = int(dataset_ref.split(":", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValidationFailedError(
            "dataset must look like 'dataset:<id>'", code="invalid_dataset"
        ) from exc
    source = get_dataset(session, dataset_id)
    frame = read_frame(ctx, source)
    target_column = target or ("target" if "target" in frame.columns else str(frame.columns[-1]))
    _check_target_has_classes(frame, target_column)
    try:
        schema = infer_schema(frame, target_column)
        validated = schema.validate_frame(frame, require_target=True)
    except SchemaError as exc:
        raise ValidationFailedError(
            f"Cannot build a model schema from dataset {dataset_id}: {exc}",
            code="schema_mismatch",
            details=exc.to_dict(),
        ) from exc
    check_reference(frame, schema)
    # Store labels as class names: with numeric class names (1/2, 3..8) the encoded positions
    # would be read back as names and shift every label by one.
    validated[schema.target] = schema.decode_labels(validated[schema.target].tolist())
    path = _write_frame(ctx, validated, "reference", model_name)
    dataset = Dataset(
        name=f"{model_name} reference (from {source.name})",
        model_name=model_name,
        kind="reference",
        path=_relative(ctx, path),
        n_rows=len(validated),
        n_cols=int(validated.shape[1]),
        columns=[str(c) for c in validated.columns],
        profile=profile_frame(validated, schema),
        created_by=actor,
    )
    session.add(dataset)
    session.flush()
    return dataset, schema


def set_reference(
    ctx: AppContext, session: Session, model: MLModel, dataset_id: int, *, actor: str | None
) -> MLModel:
    """Explicitly switch a model's reference data to an existing dataset (validated)."""
    from driftwise.services.models import schema_of

    dataset = get_dataset(session, dataset_id)
    schema = schema_of(model)
    frame = read_frame(ctx, dataset)
    _validate_against(frame, schema, require_target=True)
    check_reference(frame, schema)
    previous_id = model.reference_dataset_id
    if previous_id == dataset.id:
        return model  # already the reference: nothing changes, no event
    model.reference_dataset_id = dataset.id
    model.updated_at = utcnow()
    if dataset.model_name is None:
        dataset.model_name = model.name
    events.emit(
        session,
        "reference.changed",
        f"Reference data for {model.display_name} set to '{dataset.name}'",
        message=f"{dataset.n_rows} rows; future drift checks and retrains use this dataset",
        severity="info",
        model_name=model.name,
        payload={"dataset_id": dataset.id, "previous_dataset_id": previous_id},
        actor=actor,
        commit=False,
    )
    session.commit()
    return model


def delete_dataset(
    ctx: AppContext, session: Session, dataset_id: int, *, actor: str | None
) -> None:
    """Delete a dataset row and its file. Refused (409) while it is a model's reference."""
    dataset = get_dataset(session, dataset_id)
    users = sorted(
        session.scalars(select(MLModel.name).where(MLModel.reference_dataset_id == dataset.id))
    )
    if users:
        raise ConflictError(
            f"Dataset {dataset_id} is the reference of {', '.join(users)}; "
            "point those models at another reference first",
            code="dataset_in_use",
            details={"models": users},
        )
    path = dataset_path(ctx, dataset)
    name, model_name, kind, n_rows = dataset.name, dataset.model_name, dataset.kind, dataset.n_rows
    session.delete(dataset)
    events.emit(
        session,
        "dataset.deleted",
        f"Dataset '{name}' deleted",
        message=f"{kind} dataset, {n_rows} rows",
        severity="info",
        model_name=model_name,
        payload={"dataset_id": dataset_id, "kind": kind},
        actor=actor,
        commit=False,
    )
    session.commit()
    # Only files inside DATA_DIR are ever removed (a row could hold an absolute path).
    data_dir = ctx.settings.data_dir.resolve()
    resolved = path.resolve()
    if resolved.is_relative_to(data_dir):
        remove_file(resolved)
    else:  # pragma: no cover - defensive: rows written by Driftwise are always relative
        logger.warning("Not deleting %s: outside DATA_DIR", resolved)


def ignored_columns(session: Session, model: MLModel) -> list[str]:
    """Columns of the upload a model was created from that it does not use.

    Text, boolean and other non-numeric columns are left out of an inferred schema (categorical
    features are a non-goal); this lists them so the console can say so. Empty for built-in
    datasets and when the source upload has since been deleted.
    """
    if not model.dataset.startswith("dataset:"):
        return []
    try:
        source = session.get(Dataset, int(model.dataset.split(":", 1)[1]))
    except ValueError:
        return []
    if source is None:
        return []
    schema = model.schema or {}
    used = {f.get("name") for f in schema.get("features", [])} | {schema.get("target")}
    return [str(c) for c in source.columns or [] if c not in used]


def load_reference(ctx: AppContext, session: Session, model: MLModel) -> pd.DataFrame:
    """The model's reference frame with an encoded integer target column."""
    if model.reference_dataset_id is None:
        raise ValidationFailedError(
            f"Model '{model.name}' has no reference dataset", code="no_reference"
        )
    dataset = get_dataset(session, model.reference_dataset_id)
    return read_frame(ctx, dataset)
