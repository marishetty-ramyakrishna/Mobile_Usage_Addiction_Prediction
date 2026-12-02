
import json
import time
import hashlib
import joblib
import mlflow
import numpy as np

from pathlib import Path
from mlflow.tracking import MlflowClient

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.data_ingestion.data_ingestion import load_data
from src.feature_engineering.feature_engineering import create_features
from src.data_preprocessing.data_preprocessing import split_data


# ============================================================
# 1. CONFIGURATION
# ============================================================

EXPERIMENT_NAME = "Mobile Usage Addiction Prediction"

MODEL_NAMES = [
    "Linear_Regression",
    "Decision_Tree",
    "Random_Forest_Optuna",
    "Gradient_Boosting",
    "SVR",
    "KNN",
    "Ridge",
    "Lasso"
]


# ============================================================
# 2. CREATE COMPONENT IDENTIFIERS
# ============================================================

def make_json_safe(value):

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {
            str(k): make_json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_json_safe(v) for v in value]

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    return repr(value)


def create_fingerprint(obj, fitted_attributes=None):

    payload = {
        "class": obj.__class__.__name__,
        "parameters": make_json_safe(
            obj.get_params(deep=False)
        )
    }

    if fitted_attributes:

        payload["fitted_state"] = {
            name: make_json_safe(getattr(obj, name))
            for name in fitted_attributes
            if hasattr(obj, name)
        }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        default=str
    )

    fingerprint = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()[:12]

    return f"{obj.__class__.__name__}_{fingerprint}"


# ============================================================
# 3. FIND FITTED SCALERS AND ENCODERS
# ============================================================

def find_components(obj, target_class, visited=None):

    if visited is None:
        visited = set()

    if id(obj) in visited:
        return []

    visited.add(id(obj))

    found = []

    if isinstance(obj, target_class):
        found.append(obj)

    if isinstance(obj, Pipeline):

        for _, step in obj.steps:

            found.extend(
                find_components(
                    step,
                    target_class,
                    visited
                )
            )

    elif isinstance(obj, ColumnTransformer):

        for _, transformer, _ in obj.transformers_:

            if transformer not in ("drop", "passthrough"):

                found.extend(
                    find_components(
                        transformer,
                        target_class,
                        visited
                    )
                )

    return found


def get_component_ids(model):

    scalers = find_components(model, StandardScaler)
    encoders = find_components(model, OneHotEncoder)

    if scalers:

        scaler_id = create_fingerprint(
            scalers[0],
            ["mean_", "scale_", "var_", "n_features_in_"]
        )

    else:
        scaler_id = "not_used"

    if encoders:

        encoder_id = create_fingerprint(
            encoders[0],
            ["categories_", "drop_idx_", "n_features_in_"]
        )

    else:
        encoder_id = "not_used"

    return scaler_id, encoder_id


def get_feature_selector_id(artifact):

    selected_features = artifact.get(
        "selected_features",
        []
    )

    serialized = json.dumps(
        make_json_safe(selected_features),
        sort_keys=True
    )

    fingerprint = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()[:12]

    return f"FeatureSelector_{fingerprint}"


# ============================================================
# 4. UPDATE ONE EXISTING MODEL RUN
# ============================================================

def update_model_tracking(
    client,
    run_id,
    model_name,
    artifact,
    model_path,
    X_test
):

    model = artifact["model"]

    # Model identifier
    client.log_param(
        run_id,
        "model_id",
        run_id
    )

    # Scaler and encoder identifiers
    scaler_id, encoder_id = get_component_ids(model)

    client.log_param(
        run_id,
        "scaler_id",
        scaler_id
    )

    client.log_param(
        run_id,
        "encoder_id",
        encoder_id
    )

    # Feature selector identifier
    feature_selector_id = get_feature_selector_id(artifact)

    client.log_param(
        run_id,
        "feature_selector_id",
        feature_selector_id
    )

    # Model size
    model_size_mb = model_path.stat().st_size / (1024 ** 2)

    client.log_metric(
        run_id,
        "model_size_mb",
        model_size_mb
    )

    # Prediction time
    model.predict(X_test.iloc[:1])

    repetitions = 3

    start_time = time.perf_counter()

    for _ in range(repetitions):
        model.predict(X_test)

    test_time = (
        time.perf_counter() - start_time
    ) / repetitions

    prediction_time_per_sample = (
        test_time / len(X_test)
    ) * 1000

    client.log_metric(
        run_id,
        "test_time_seconds",
        test_time
    )

    client.log_metric(
        run_id,
        "prediction_time_per_sample_ms",
        prediction_time_per_sample
    )

    client.log_metric(
        run_id,
        "test_sample_count",
        len(X_test)
    )

    # Original training time was not recorded
    client.log_param(
        run_id,
        "training_time_status",
        "not_recorded_during_original_training"
    )

    print("\nModel:", model_name)
    print("Model ID:", run_id)
    print("Scaler ID:", scaler_id)
    print("Encoder ID:", encoder_id)
    print("Feature Selector ID:", feature_selector_id)
    print("Model Size:", round(model_size_mb, 3), "MB")
    print("Test Prediction Time:", round(test_time, 6), "seconds")


# ============================================================
# 5. UPDATE EXISTING MLFLOW RUNS ONLY
# ============================================================

def main():

    print("\n==============================================")
    print("MLFLOW UPDATE-ONLY MODE")
    print("NO MODEL TRAINING OR OPTUNA TUNING")
    print("==============================================")

    project_root = Path(__file__).resolve().parent

    tracking_db = project_root / "mlflow.db"

    mlflow.set_tracking_uri(
        f"sqlite:///{tracking_db.as_posix()}"
    )

    client = MlflowClient()

    # Find existing experiment
    experiment = client.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise RuntimeError(
            "Existing MLflow experiment was not found."
        )

    # Prepare test data only
    print("\nLoading dataset...")

    df = load_data()

    print("\nPerforming feature engineering...")

    df = create_features(df)

    print("\nPreparing test data...")

    X_train, X_test, y_train, y_test = split_data(df)

    # Find existing MLflow runs
    print("\nFinding existing MLflow model runs...")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        max_results=1000
    )

    run_lookup = {}

    for run in runs:

        run_name = run.data.tags.get("mlflow.runName")

        if run_name in MODEL_NAMES:

            previous = run_lookup.get(run_name)

            if (
                previous is None
                or run.info.start_time > previous.info.start_time
            ):

                run_lookup[run_name] = run

    model_dir = project_root / "models"

    updated_count = 0
    skipped_count = 0

    # Update only models with existing saved files and runs
    for model_name in MODEL_NAMES:

        print("\n" + "=" * 55)
        print("Checking:", model_name)
        print("=" * 55)

        model_path = model_dir / f"{model_name}.joblib"

        if not model_path.exists():

            print("Saved model file not found. Skipping.")

            skipped_count += 1
            continue

        if model_name not in run_lookup:

            print("Existing MLflow run not found. Skipping.")

            skipped_count += 1
            continue

        print("Loading existing model...")

        artifact = joblib.load(model_path)

        if not isinstance(artifact, dict) or "model" not in artifact:

            print("Unexpected model artifact format. Skipping.")

            skipped_count += 1
            continue

        run_id = run_lookup[model_name].info.run_id

        update_model_tracking(
            client,
            run_id,
            model_name,
            artifact,
            model_path,
            X_test
        )

        print("Existing MLflow run updated successfully.")

        updated_count += 1

    print("\n==============================================")
    print("MLFLOW UPDATE COMPLETED")
    print("==============================================")

    print("Models updated:", updated_count)
    print("Models skipped:", skipped_count)

    print("\nNo models were trained.")
    print("No Optuna tuning was performed.")
    print("No model files were overwritten.")
    print("No comparison CSV was generated.")


if __name__ == "__main__":
    main()
