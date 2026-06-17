import math
from pydantic import BaseModel, ConfigDict, Field


def finite_float(v: float) -> float:
    if math.isnan(v) or math.isinf(v):
        raise ValueError("Value must not be NaN or infinite.")
    return v


class HousingFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    MedInc: float = Field(..., gt=0, le=20,
        description="Median income in block group (must be > 0 and <= 20).",
        examples=[8.3252])
    HouseAge: float = Field(..., gt=0, le=100,
        description="Median house age in block group (must be between 0 and 100).",
        examples=[41.0])
    AveRooms: float = Field(..., gt=0, le=50,
        description="Average number of rooms per household (must be > 0 and <= 50).",
        examples=[6.9841])
    AveBedrms: float = Field(..., gt=0, le=20,
        description="Average number of bedrooms per household (must be > 0 and <= 20).",
        examples=[1.0238])
    Population: float = Field(..., gt=0, le=100000,
        description="Block group population (must be > 0 and <= 100000).",
        examples=[322.0])
    AveOccup: float = Field(..., gt=0, le=20,
        description="Average number of household members (must be > 0 and <= 20).",
        examples=[2.5556])
    Latitude: float = Field(..., ge=32.0, le=42.0,
        description="Block group latitude (California range: 32.0 to 42.0).",
        examples=[37.88])
    Longitude: float = Field(..., ge=-124.0, le=-114.0,
        description="Block group longitude (California range: -124.0 to -114.0).",
        examples=[-122.23])


class PredictionResponse(BaseModel):
    prediction: float = Field(..., description="Predicted median house value.")
    unit: str = Field(..., description="Prediction unit. The California Housing target is expressed in 100,000 USD.")
    approx_value_usd: float = Field(..., description="Approximate predicted value in USD.")
    model_name: str = Field(..., description="MLflow registered model name.")
    model_uri: str = Field(..., description="MLflow model URI used by the API.")


class BatchPredictionRow(BaseModel):
    row_id: int = Field(..., ge=1, description="1-based row index from the uploaded CSV.")
    features: dict[str, float | None] = Field(..., description="Feature values used for inference in this row.")
    prediction: float | None = Field(default=None, description="Predicted value in model units (100,000 USD). Null for invalid rows.")
    approx_value_usd: float | None = Field(default=None, description="Approximate predicted value in USD. Null for invalid rows.")
    error: str | None = Field(default=None, description="Validation or processing error for this row. Null for valid rows.")


class BatchPredictionSummary(BaseModel):
    total_rows: int = Field(..., ge=0, description="Total number of rows received in the CSV.")
    valid_rows: int = Field(..., ge=0, description="Number of rows successfully scored.")
    invalid_rows: int = Field(..., ge=0, description="Number of rows rejected due to validation or parsing errors.")
    unit: str = Field(..., description="Prediction unit. The California Housing target is expressed in 100,000 USD.")
    model_name: str = Field(..., description="MLflow registered model name.")
    model_uri: str = Field(..., description="MLflow model URI used by the batch endpoint.")


class BatchInputMetrics(BaseModel):
    input_requests_total: int = Field(..., ge=0)
    input_rows_total: int = Field(..., ge=0)
    schema_valid_rate: float = Field(..., ge=0, le=1)
    missing_columns_count: int = Field(..., ge=0)
    extra_columns_count: int = Field(..., ge=0)
    missing_rate_by_feature: dict[str, float] = Field(...)
    coercion_error_rate_by_feature: dict[str, float] = Field(...)
    out_of_range_rate_by_feature: dict[str, float] = Field(...)
    duplicate_row_rate: float = Field(..., ge=0, le=1)
    invalid_row_rate: float = Field(..., ge=0, le=1)


class BatchPredictionResponse(BaseModel):
    summary: BatchPredictionSummary
    input_metrics: BatchInputMetrics
    rows: list[BatchPredictionRow]
    required_features: list[str]


class ModelInfoResponse(BaseModel):
    name: str
    alias: str
    version: str
    run_id: str | None
    model_uri: str
    source: str | None
    status: str | None
    params: dict[str, str]
    metrics: dict[str, float]
    tags: dict[str, str]


class HealthResponse(BaseModel):
    status: str
    model_uri: str


class AgentChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Current user message to send to the agent.")
    input_items: list[dict[str, object]] = Field(
        default_factory=list,
        description="Opaque agent conversation items returned by previous turns.")
    max_turns: int = Field(default=6, ge=1, le=10, description="Maximum internal agent turns for this request.")


class AgentChatResponse(BaseModel):
    assistant_message: str = Field(..., description="Final assistant message to render in chat.")
    input_items: list[dict[str, object]] = Field(..., description="Updated opaque conversation items for the next turn.")
    tool_calls: int = Field(..., description="Number of MCP tool calls executed during this turn.")
    model: str = Field(..., description="Model used by the agent runtime.")