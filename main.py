
import joblib
from pathlib import Path

from src.data_ingestion.data_ingestion import load_data
from src.feature_engineering.feature_engineering import create_features
from src.data_preprocessing.data_preprocessing import split_data
from src.model_building.model_building import build_and_tune_model
from src.model_evaluation.model_evaluation import evaluate_model


def main():

    # 1. Data Ingestion
    df = load_data()

    # 2. Feature Engineering
    df = create_features(df)

    # 3. Data Preprocessing
    X_train, X_test, y_train, y_test = split_data(df)

    # 4. Model Building and Hyperparameter Tuning
    final_model, final_features, study = build_and_tune_model(
        X_train,
        y_train
    )

    # Select the same features used during training
    X_train_selected = X_train[final_features]
    X_test_selected = X_test[final_features]

    # 5. Model Evaluation
    results = evaluate_model(
        final_model,
        X_train_selected,
        X_test_selected,
        y_train,
        y_test
    )

    # Save final model
    project_root = Path(__file__).resolve().parent
    model_dir = project_root / "models"
    model_dir.mkdir(exist_ok=True)

    model_path = model_dir / "final_mobile_addiction_model_optuna.joblib"

    model_artifact = {
        "model": final_model,
        "selected_features": final_features,
        "target": "addiction_level"
    }

    joblib.dump(model_artifact, model_path)

    print("\nModel saved successfully:", model_path)
    print("\nPipeline execution completed.")


if __name__ == "__main__":
    main()
