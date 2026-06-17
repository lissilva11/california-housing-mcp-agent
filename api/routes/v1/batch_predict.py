from dataclasses import dataclass, field
from io import StringIO
from threading import Lock
from typing import Any

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import ValidationError

from api.model_loader import get_model_uri
from api.routes.v1.common import (
    BATCH_MAX_FILE_BYTES,
    BATCH_MAX_ROWS,
    FEATURE_NAMES,
    MLFLOW_MODEL_NAME,
)
from api.schemas import (
    BatchInputMetrics,
    BatchPredictionResponse,
    BatchPredictionRow,
    BatchPredictionSummary,
    HousingFeatures,
)

router = APIRouter()
_INPUT_COUNTER_LOCK = Lock()
_INPUT_REQUESTS_TOTAL = 0
_INPUT_ROWS_TOTAL = 0


def _extract_feature_constraints() -> dict[str, dict[str, float | None]]:
    constraints: dict[str, dict[str, float | None]] = {}
    for feature in FEATURE_NAMES:
        field = HousingFeatures.model_fields[feature]
        feature_constraints: dict[str, float | None] = {
            "gt": None,
            "ge": None,
            "lt": None,
            "le": None,
        }
        for metadata in field.metadata:
            for key in feature_constraints:
                value = getattr(metadata, key, None)
                if value is not None:
                    feature_constraints[key] = float(value)
        constraints[feature] = feature_constraints
    return constraints


FEATURE_CONSTRAINTS = _extract_feature_constraints()


@dataclass
class _RowProcessingResult:
    rows_output: list[BatchPredictionRow] = field(default_factory=list)
    valid_records: list[dict[str, float]] = field(default_factory=list)
    valid_positions: list[int] = field(default_factory=list)
    missing_counts: dict[str, int] = field(default_factory=lambda: _zero_feature_counts())
    coercion_error_counts: dict[str, int] = field(default_factory=lambda: _zero_feature_counts())
    out_of_range_counts: dict[str, int] = field(default_factory=lambda: _zero_feature_counts())
    duplicate_rows_count: int = 0


def _zero_feature_counts() -> dict[str, int]:
    return {feature: 0 for feature in FEATURE_NAMES}


def _format_validation_error(error: ValidationError) -> str:
    messages: list[str] = []
    for detail in error.errors():
        loc = ".".join(str(item) for item in detail.get("loc", []))
        msg = str(detail.get("msg", "invalid value"))
        messages.append(f"{loc}: {msg}" if loc else msg)
    return " | ".join(messages) if messages else "Invalid row."


def _register_batch_input(total_rows: int) -> tuple[int, int]:
    global _INPUT_REQUESTS_TOTAL, _INPUT_ROWS_TOTAL
    with _INPUT_COUNTER_LOCK:
        _INPUT_REQUESTS_TOTAL += 1
        _INPUT_ROWS_TOTAL += total_rows
        return _INPUT_REQUESTS_TOTAL, _INPUT_ROWS_TOTAL


def _is_out_of_range(feature: str, value: float) -> bool:
    constraints = FEATURE_CONSTRAINTS[feature]
    gt = constraints["gt"]
    ge = constraints["ge"]
    lt = constraints["lt"]
    le = constraints["le"]

    if gt is not None and not value > gt:
        return True
    if ge is not None and not value >= ge:
        return True
    if lt is not None and not value < lt:
        return True
    if le is not None and not value <= le:
        return True

    return False


def _normalize_row_features(
    row: pd.Series,
    missing_counts: dict[str, int],
    coercion_error_counts: dict[str, int],
    out_of_range_counts: dict[str, int],
) -> dict[str, float | None]:
    normalized: dict[str, float | None] = {}
    for feature in FEATURE_NAMES:
        value = row.get(feature)
        if pd.isna(value):
            missing_counts[feature] += 1
            normalized[feature] = None
            continue
        if isinstance(value, str) and not value.strip():
            missing_counts[feature] += 1
            normalized[feature] = None
            continue
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            coercion_error_counts[feature] += 1
            normalized[feature] = None
            continue

        if _is_out_of_range(feature, numeric_value):
            out_of_range_counts[feature] += 1

        normalized[feature] = numeric_value

    return normalized


def _rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _per_feature_rate(counts: dict[str, int], total_rows: int) -> dict[str, float]:
    return {
        feature: _rate(counts[feature], total_rows)
        for feature in FEATURE_NAMES
    }


def _compute_input_metrics(
    *,
    request_rows_total: int,
    valid_rows: int,
    invalid_rows: int,
    missing_columns_count: int,
    extra_columns_count: int,
    missing_counts: dict[str, int],
    coercion_error_counts: dict[str, int],
    out_of_range_counts: dict[str, int],
    duplicate_rows_count: int,
) -> BatchInputMetrics:
    # [BASE] Proxy de calidad de datos de entrada para observabilidad batch.
    input_requests_total, input_rows_total = _register_batch_input(request_rows_total)

    return BatchInputMetrics(
        input_requests_total=input_requests_total,
        input_rows_total=input_rows_total,
        schema_valid_rate=_rate(valid_rows, request_rows_total),
        missing_columns_count=missing_columns_count,
        extra_columns_count=extra_columns_count,
        missing_rate_by_feature=_per_feature_rate(missing_counts, request_rows_total),
        coercion_error_rate_by_feature=_per_feature_rate(
            coercion_error_counts,
            request_rows_total,
        ),
        out_of_range_rate_by_feature=_per_feature_rate(
            out_of_range_counts,
            request_rows_total,
        ),
        duplicate_row_rate=_rate(duplicate_rows_count, request_rows_total),
        invalid_row_rate=_rate(invalid_rows, request_rows_total),
    )


def _ensure_model_loaded(request: Request) -> Any:
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return model


def _read_csv_dataframe(content: bytes) -> pd.DataFrame:
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(content) > BATCH_MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max allowed size is {BATCH_MAX_FILE_BYTES} bytes.",
        )

    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="CSV must be UTF-8 encoded.",
        ) from exc

    try:
        df = pd.read_csv(StringIO(decoded))
    except Exception as exc:  # pragma: no cover - parser internals depend on pandas
        raise HTTPException(status_code=400, detail=f"Invalid CSV format: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV has no rows to score.")

    if len(df) > BATCH_MAX_ROWS:
        raise HTTPException(
            status_code=413,
            detail=f"Too many rows. Max allowed rows is {BATCH_MAX_ROWS}.",
        )

    return df


def _validate_schema_or_raise(
    df: pd.DataFrame,
    request_rows_total: int,
) -> list[str]:
    missing_features = [feature for feature in FEATURE_NAMES if feature not in df.columns]
    extra_features = [column for column in df.columns if column not in FEATURE_NAMES]
    if missing_features:
        input_requests_total, input_rows_total = _register_batch_input(request_rows_total)
        raise HTTPException(
            status_code=400,
            detail={
                "message": "CSV schema mismatch.",
                "missing_features": missing_features,
                "missing_columns_count": len(missing_features),
                "extra_columns_count": len(extra_features),
                "required_features": FEATURE_NAMES,
                "received_columns": list(df.columns),
                "input_requests_total": input_requests_total,
                "input_rows_total": input_rows_total,
            },
        )
    return extra_features


def _process_rows(df: pd.DataFrame) -> _RowProcessingResult:
    result = _RowProcessingResult(
        duplicate_rows_count=int(df[FEATURE_NAMES].duplicated().sum()),
    )

    for row_id, (_, row) in enumerate(df[FEATURE_NAMES].iterrows(), start=1):
        raw_features = _normalize_row_features(
            row=row,
            missing_counts=result.missing_counts,
            coercion_error_counts=result.coercion_error_counts,
            out_of_range_counts=result.out_of_range_counts,
        )

        try:
            validated = HousingFeatures(**raw_features)
        except ValidationError as exc:
            result.rows_output.append(
                BatchPredictionRow(
                    row_id=row_id,
                    features=raw_features,
                    prediction=None,
                    approx_value_usd=None,
                    error=_format_validation_error(exc),
                )
            )
            continue

        result.valid_records.append(validated.model_dump())
        result.valid_positions.append(len(result.rows_output))
        result.rows_output.append(
            BatchPredictionRow(
                row_id=row_id,
                features=raw_features,
                prediction=None,
                approx_value_usd=None,
                error=None,
            )
        )

    return result


def _apply_predictions(model: Any, result: _RowProcessingResult) -> None:
    if not result.valid_records:
        return

    X_batch = pd.DataFrame(result.valid_records, columns=FEATURE_NAMES)
    predictions = model.predict(X_batch)

    if len(predictions) != len(result.valid_records):
        raise HTTPException(
            status_code=500,
            detail="Model returned an unexpected number of predictions.",
        )

    for idx, raw_prediction in enumerate(predictions):
        row_position = result.valid_positions[idx]
        current_row = result.rows_output[row_position]
        prediction = float(raw_prediction)
        result.rows_output[row_position] = BatchPredictionRow(
            row_id=current_row.row_id,
            features=current_row.features,
            prediction=prediction,
            approx_value_usd=prediction * 100_000,
            error=None,
        )


@router.post(
    "/batch-predict",
    response_model=BatchPredictionResponse,
    operation_id="batch_predict_house_prices",
    summary="Predict California house prices in batch from CSV",
    description=(
        "Upload a CSV file with California Housing features and return row-level "
        "predictions. Invalid rows are returned with per-row validation errors."
    ),
    tags=["prediction"],
)
async def batch_predict_house_prices(
    request: Request,
    file: UploadFile = File(...),
) -> BatchPredictionResponse:
    # [BASE] Flujo principal de parsing + validacion + prediccion por lotes.
    model = _ensure_model_loaded(request)
    content = await file.read()
    df = _read_csv_dataframe(content)
    request_rows_total = len(df)
    extra_features = _validate_schema_or_raise(df, request_rows_total)
    row_result = _process_rows(df)
    _apply_predictions(model, row_result)

    valid_rows = len(row_result.valid_records)
    invalid_rows = len(row_result.rows_output) - valid_rows

    input_metrics = _compute_input_metrics(
        request_rows_total=request_rows_total,
        valid_rows=valid_rows,
        invalid_rows=invalid_rows,
        missing_columns_count=0,
        extra_columns_count=len(extra_features),
        missing_counts=row_result.missing_counts,
        coercion_error_counts=row_result.coercion_error_counts,
        out_of_range_counts=row_result.out_of_range_counts,
        duplicate_rows_count=row_result.duplicate_rows_count,
    )

    # TODO(alumno): opcional. añadir nuevas metricas agregadas de batch
    # manteniendo compatibilidad con el response_model actual.
    return BatchPredictionResponse(
        summary=BatchPredictionSummary(
            total_rows=len(row_result.rows_output),
            valid_rows=valid_rows,
            invalid_rows=invalid_rows,
            unit="100,000 USD",
            model_name=MLFLOW_MODEL_NAME,
            model_uri=get_model_uri(),
        ),
        input_metrics=input_metrics,
        rows=row_result.rows_output,
        required_features=FEATURE_NAMES,
    )
