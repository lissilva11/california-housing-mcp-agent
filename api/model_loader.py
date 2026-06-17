import os
from typing import Any

import mlflow
import mlflow.pyfunc

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "california-housing-model")
MLFLOW_MODEL_ALIAS = os.getenv("MLFLOW_MODEL_ALIAS", "champion")


def configure_mlflow() -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


def get_model_uri() -> str:
    return f"models:/{MLFLOW_MODEL_NAME}@{MLFLOW_MODEL_ALIAS}"


def load_model() -> Any:
    configure_mlflow()
    return mlflow.pyfunc.load_model(get_model_uri())
