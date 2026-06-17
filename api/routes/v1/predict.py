from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from mlflow import MlflowClient

from api.model_loader import configure_mlflow, get_model_uri
from api.routes.v1.common import FEATURE_NAMES, MLFLOW_MODEL_ALIAS, MLFLOW_MODEL_NAME
from api.schemas import HousingFeatures, ModelInfoResponse, PredictionResponse

router = APIRouter()


@router.post(
    "/predict",
    response_model=PredictionResponse,
    operation_id="predict_house_price",
    summary="Predict California house price",
    description=(
        "Predict the median house value using the deployed California Housing "
        "regression model. The prediction is returned in units of 100,000 USD."
    ),
    tags=["prediction", "agentic"],
)
def predict_house_price(
    features: HousingFeatures,
    request: Request,
) -> PredictionResponse:
    model = request.app.state.model

    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    data = features.model_dump()
    X = pd.DataFrame([data])[FEATURE_NAMES]
    prediction = float(model.predict(X)[0])
    approx_value_usd = round(prediction * 100_000, 2)

    return PredictionResponse(
        prediction=prediction,
        unit="100,000 USD",
        approx_value_usd=approx_value_usd,
        model_name=MLFLOW_MODEL_NAME,
        model_uri=get_model_uri(),
    )


@router.get(
    "/model-info",
    response_model=ModelInfoResponse,
    operation_id="get_model_info",
    summary="Get MLflow model metadata",
    description=(
        "Return metadata for the currently deployed MLflow registered model. "
        "This includes the model alias, version, run id, source path, parameters, "
        "metrics and relevant tags."
    ),
    tags=["metadata", "mlflow", "agentic"],
)
def get_model_info() -> ModelInfoResponse:
    configure_mlflow()
    client = MlflowClient()

    model_version = client.get_model_version_by_alias(
        name=MLFLOW_MODEL_NAME,
        alias=MLFLOW_MODEL_ALIAS,
    )

    run_id = model_version.run_id
    run = client.get_run(run_id) if run_id else None

    params: dict[str, str] = {}
    metrics: dict[str, float] = {}
    tags: dict[str, str] = {}

    if run is not None:
        params = dict(run.data.params)
        metrics = {key: float(value) for key, value in run.data.metrics.items()}
        tags.update(dict(run.data.tags))

    if model_version.tags:
        tags.update(dict(model_version.tags))

    return ModelInfoResponse(
        name=MLFLOW_MODEL_NAME,
        alias=MLFLOW_MODEL_ALIAS,
        version=str(model_version.version),
        run_id=run_id,
        model_uri=get_model_uri(),
        source=model_version.source,
        status=str(model_version.status) if model_version.status else None,
        params=params,
        metrics=metrics,
        tags=tags,
    )


@router.get(
    "/schema",
    operation_id="get_expected_schema",
    summary="Get expected prediction schema",
    description=(
        "Return the required feature names and an example payload for the "
        "California Housing prediction model."
    ),
    tags=["schema", "agentic"],
)
def get_expected_schema() -> dict[str, Any]:
    return {
        "required_features": FEATURE_NAMES,
        "example": {
            "MedInc": 8.3252,
            "HouseAge": 41.0,
            "AveRooms": 6.9841,
            "AveBedrms": 1.0238,
            "Population": 322.0,
            "AveOccup": 2.5556,
            "Latitude": 37.88,
            "Longitude": -122.23,
        },
    }