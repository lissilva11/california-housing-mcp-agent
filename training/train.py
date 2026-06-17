import os
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

# -----------------------------------------------------------------------------
# GUIA RAPIDA DE LA PRACTICA
# [ALUMNO] Bloques a modificar:
#   1) build_candidates(): modelos, pipelines e hiperparametros.
#   2) Criterio de seleccion del mejor modelo (best_result).
#   3) Regla de registro condicional frente al historico (should_register).
# [BASE] Bloques ya resueltos:
#   - carga y particion de datos
#   - calculo de metricas
#   - log de modelo/artefactos en MLflow
# -----------------------------------------------------------------------------

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "california-housing")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "california-housing-model")
MLFLOW_MODEL_ALIAS = os.getenv("MLFLOW_MODEL_ALIAS", "champion")
MLFLOW_METRIC_EPSILON = float(os.getenv("MLFLOW_METRIC_EPSILON", "1e-6"))
TRACKED_METRICS = ("r2_test", "mae_test", "mse_test")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


def build_candidates() -> dict[str, dict[str, Any]]:
    linear_params: dict[str, Any] = {}
    random_forest_params = {
        "n_estimators": 300,
        "random_state": 42,
        "n_jobs": -1,
    }
    xgboost_params = {
        "n_estimators": 500,
        "learning_rate": 0.03,
        "max_depth": 5,
        "min_child_weight": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": -1,
        "tree_method": "hist",
        "objective": "reg:squarederror",
    }

    return {
        "linear_regression": {
            "pipeline": Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    ("model", LinearRegression()),
                ]
            ),
            "params": linear_params,
        },
        "random_forest_regressor": {
            "pipeline": Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    ("model", RandomForestRegressor(**random_forest_params)),
                ]
            ),
            "params": random_forest_params,
        },
        "xgboost_regressor": {
            "pipeline": Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    ("model", XGBRegressor(**xgboost_params)),
                ]
            ),
            "params": xgboost_params,
        },
    }


def evaluate_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    # [BASE] Helper comun para entrenar y calcular metricas de test.
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    return {
        "r2_test": float(r2_score(y_test, y_pred)),
        "mae_test": float(mean_absolute_error(y_test, y_pred)),
        "mse_test": float(mean_squared_error(y_test, y_pred)),
    }


def is_better_than_reference(
    candidate_metrics: dict[str, float],
    reference_metrics: dict[str, float],
    epsilon: float = MLFLOW_METRIC_EPSILON,
) -> bool:
    # El candidato debe mejorar en las 3 métricas con un margen mínimo epsilon
    better_r2  = candidate_metrics["r2_test"]  > reference_metrics["r2_test"]  + epsilon
    better_mae = candidate_metrics["mae_test"] < reference_metrics["mae_test"] - epsilon
    better_mse = candidate_metrics["mse_test"] < reference_metrics["mse_test"] - epsilon

    return better_r2 and better_mae and better_mse


def extract_tracked_metrics(run_metrics: dict[str, float]) -> dict[str, float] | None:
    if not all(metric_name in run_metrics for metric_name in TRACKED_METRICS):
        return None
    return {metric_name: float(run_metrics[metric_name]) for metric_name in TRACKED_METRICS}


def get_latest_registered_version(
    client: MlflowClient,
    model_name: str,
) -> dict[str, float] | None:
    # [BASE] Toma la ultima version registrada (por numero de version)
    # y devuelve sus metricas de referencia para comparacion.
    try:
        client.get_registered_model(model_name)
    except MlflowException:
        return None

    model_versions = client.search_model_versions(f"name='{model_name}'")
    if not model_versions:
        return None

    latest_version = max(model_versions, key=lambda model_version: int(model_version.version))

    if not latest_version.run_id:
        return None

    run = client.get_run(latest_version.run_id)
    return extract_tracked_metrics(run.data.metrics)


def main() -> None:
    # [BASE] Carga de dataset y split de entrenamiento/test.
    dataset = fetch_california_housing(as_frame=True)

    X: pd.DataFrame = dataset.data
    y: pd.Series = dataset.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    common_tags = {
        "task": "regression",
        "dataset": "california_housing",
        "target": "median_house_value",
        "target_unit": "100000_usd",
        "framework": "scikit-learn",
    }

    candidate_results: list[dict[str, Any]] = []

    with mlflow.start_run(run_name="model-selection-california-housing") as run:
        mlflow.set_tags(common_tags)

        candidates = build_candidates()

        for candidate_name, candidate_info in candidates.items():
            pipeline: Pipeline = candidate_info["pipeline"]
            params: dict[str, Any] = candidate_info["params"]

            with mlflow.start_run(run_name=f"candidate-{candidate_name}", nested=True):
                metrics = evaluate_pipeline(
                    pipeline=pipeline,
                    X_train=X_train,
                    y_train=y_train,
                    X_test=X_test,
                    y_test=y_test,
                )

                mlflow.log_param("model_type", candidate_name)
                if params:
                    mlflow.log_params({f"model__{key}": value for key, value in params.items()})
                mlflow.log_metrics(metrics)
                mlflow.set_tags({**common_tags, "candidate_model": candidate_name})

            candidate_results.append(
                {
                    "candidate_name": candidate_name,
                    "pipeline": pipeline,
                    "metrics": metrics,
                    "params": params,
                }
            )

        best_result = max(
            candidate_results,
            key=lambda x: (x["metrics"]["r2_test"], -x["metrics"]["mse_test"])
        )

        best_candidate_name = best_result["candidate_name"]
        best_pipeline: Pipeline = best_result["pipeline"]
        best_metrics: dict[str, float] = best_result["metrics"]

        mlflow.log_param("selected_model_type", best_result["candidate_name"])
        mlflow.log_metrics(best_metrics)

        signature = infer_signature(X_train, best_pipeline.predict(X_train))
        input_example = X_train.head(3)

        mlflow.sklearn.log_model(
            sk_model=best_pipeline,
            name="model",
            signature=signature,
            input_example=input_example,
        )

        client = MlflowClient()
        reference_metrics = get_latest_registered_version(client=client, model_name=MLFLOW_MODEL_NAME)
        should_register = (
            reference_metrics is None
            or is_better_than_reference(best_metrics, reference_metrics)
        )

        model_version: str | None = None
        if should_register:
            model_uri = f"runs:/{run.info.run_id}/model"
            registration = mlflow.register_model(model_uri=model_uri, name=MLFLOW_MODEL_NAME)
            model_version = str(registration.version)

            client.set_registered_model_alias(
                name=MLFLOW_MODEL_NAME,
                alias=MLFLOW_MODEL_ALIAS,  # "champion", viene del .env
                version=model_version,
            )

        print("Modelos evaluados correctamente")
        for candidate in candidate_results:
            print(
                f"- {candidate['candidate_name']}: "
                f"r2_test={candidate['metrics']['r2_test']:.6f}, "
                f"mae_test={candidate['metrics']['mae_test']:.6f}, "
                f"mse_test={candidate['metrics']['mse_test']:.6f}"
            )

        if should_register:
            print("\nModelo ganador registrado en MLflow")
        else:
            print("\nModelo ganador NO registrado en MLflow (no mejora al historico)")
        print(f"run_id: {run.info.run_id}")
        print(f"selected_model_type: {best_candidate_name}")
        print(f"model_name: {MLFLOW_MODEL_NAME}")
        if reference_metrics is None:
            print("reference_metrics: none (modelo no existente o sin metricas historicas validas)")
        else:
            print(f"reference_metrics: {reference_metrics}")
        print(f"model_version: {model_version}")
        if should_register:
            print(f"model_alias: {MLFLOW_MODEL_ALIAS}")
            print(f"model_uri: models:/{MLFLOW_MODEL_NAME}@{MLFLOW_MODEL_ALIAS}")
        print(f"selected_metrics: {best_metrics}")


if __name__ == "__main__":
    main()
