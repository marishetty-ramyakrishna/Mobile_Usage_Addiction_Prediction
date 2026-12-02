
import joblib
import pandas as pd

from pathlib import Path

from src.data_ingestion.data_ingestion import load_data
from src.feature_engineering.feature_engineering import create_features
from src.data_preprocessing.data_preprocessing import split_data
from src.model_evaluation.model_evaluation import evaluate_model


def main():

    project_root = Path(__file__).resolve().parent
    model_dir = project_root / "models"

    # Step 1: Load dataset
    print("\nLoading dataset...")
    df = load_data()

    # Step 2: Apply feature engineering
    print("\nApplying feature engineering...")
    df = create_features(df)

    # Step 3: Recreate the original train/test split
    print("\nSplitting dataset...")
    X_train, X_test, y_train, y_test = split_data(df)

    model_names = [
        "Linear_Regression",
        "Decision_Tree",
        "Random_Forest_Optuna",
        "Gradient_Boosting",
        "SVR",
        "KNN",
        "Ridge",
        "Lasso"
    ]

    comparison_results = []

    # Step 4: Load and evaluate saved models
    for model_name in model_names:

        model_path = model_dir / f"{model_name}.joblib"

        print("\n" + "=" * 60)
        print("Evaluating:", model_name)
        print("=" * 60)

        if not model_path.exists():
            print("Model file not found:", model_path)
            continue

        artifact = joblib.load(model_path)

        # Extract the trained pipeline
        model = (
            artifact["model"]
            if isinstance(artifact, dict)
            else artifact
        )

        results = evaluate_model(
            model,
            X_train,
            X_test,
            y_train,
            y_test
        )

        train = results.iloc[0]
        test = results.iloc[1]

        comparison_results.append({
            "Model": model_name,
            "Train_MAE": train["MAE"],
            "Train_RMSE": train["RMSE"],
            "Train_R2": train["R2 Score"],
            "Test_MAE": test["MAE"],
            "Test_RMSE": test["RMSE"],
            "Test_R2": test["R2 Score"]
        })

    # Step 5: Create comparison report
    if len(comparison_results) != 8:
        raise RuntimeError(
            f"Expected 8 models, but evaluated "
            f"{len(comparison_results)}. Check missing model files."
        )

    comparison_df = pd.DataFrame(comparison_results)

    comparison_df = comparison_df.sort_values(
        by="Test_RMSE",
        ascending=True
    ).reset_index(drop=True)

    # Save using a new filename
    output_path = project_root / "model_comparison_recovered.csv"

    comparison_df.to_csv(
        output_path,
        index=False
    )

    # Step 6: Display final results
    print("\n" + "=" * 65)
    print("RECOVERED MODEL COMPARISON")
    print("=" * 65)

    print(comparison_df.to_string(index=False))

    print("\nBest model:", comparison_df.iloc[0]["Model"])
    print("Best Test RMSE:", comparison_df.iloc[0]["Test_RMSE"])

    print("\nReport saved successfully:")
    print(output_path)


if __name__ == "__main__":
    main()
