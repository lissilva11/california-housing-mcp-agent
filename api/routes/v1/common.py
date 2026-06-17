import os

MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "california-housing-model")
MLFLOW_MODEL_ALIAS = os.getenv("MLFLOW_MODEL_ALIAS", "champion")
BATCH_MAX_ROWS = int(os.getenv("BATCH_MAX_ROWS", "20641"))
BATCH_MAX_FILE_BYTES = int(os.getenv("BATCH_MAX_FILE_BYTES", str(5 * 1024 * 1024)))
AGENT_MAX_PAYLOAD_BYTES = int(os.getenv("AGENT_MAX_PAYLOAD_BYTES", str(256 * 1024)))

FEATURE_NAMES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
