


import numpy as np
import pandas as pd
import optuna

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.data_preprocessing.data_preprocessing import create_preprocessor


RANDOM_STATE = 42
N_TRIALS = 20


def select_features(X_train, y_train):

    numeric_features = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    if not numeric_features:
        raise ValueError("No numerical features available for selection.")

    if len(numeric_features) > 1:
        correlation_matrix = X_train[numeric_features].corr()

        upper_triangle = correlation_matrix.abs().where(
            np.triu(
                np.ones(correlation_matrix.shape),
                k=1
            ).astype(bool)
        )

        high_corr_features = [
            column
            for column in upper_triangle.columns
            if (upper_triangle[column] > 0.90).any()
        ]
    else:
        high_corr_features = []

    selected_numeric = [
        feature
        for feature in numeric_features
        if feature not in high_corr_features
    ]

    if not selected_numeric:
        raise ValueError("No numerical features remain after correlation analysis.")

    numeric_imputer = SimpleImputer(strategy="median")

    X_numeric_imputed = pd.DataFrame(
        numeric_imputer.fit_transform(
            X_train[selected_numeric]
        ),
        columns=selected_numeric,
        index=X_train.index
    )

    importance_model = RandomForestRegressor(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    importance_model.fit(X_numeric_imputed, y_train)

    importance_df = pd.DataFrame({
        "Feature": selected_numeric,
        "Importance": importance_model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    print("\nRandom Forest Feature Importance:")
    print(importance_df)

    n_to_select = min(10, len(selected_numeric))

    rfe_model = RFE(
        estimator=LinearRegression(),
        n_features_to_select=n_to_select
    )

    rfe_model.fit(X_numeric_imputed, y_train)

    rfe_features = [
        feature
        for feature, selected in zip(
            selected_numeric,
            rfe_model.support_
        )
        if selected
    ]

    final_features = rfe_features + categorical_features

    print("\nHighly correlated features removed:", high_corr_features)
    print("RFE selected features:", rfe_features)
    print("Categorical features:", categorical_features)
    print("Final selected features:", final_features)

    return final_features


def build_and_tune_model(X_train, y_train):

    final_features = select_features(X_train, y_train)

    X_train_selected = X_train[final_features].copy()

    preprocessor = create_preprocessor(X_train_selected)

    rf_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ])

    def objective_rf(trial):

        params = {
            "model__n_estimators": trial.suggest_int(
                "n_estimators", 100, 500, step=50
            ),

            "model__max_depth": trial.suggest_categorical(
                "max_depth",
                [None, 5, 10, 15, 20, 30]
            ),

            "model__min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),

            "model__min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),

            "model__max_features": trial.suggest_categorical(
                "max_features",
                [1.0, "sqrt", 0.8]
            ),

            "model__bootstrap": trial.suggest_categorical(
                "bootstrap", [True, False]
            )
        }

        rf_pipeline.set_params(**params)

        cv = KFold(
            n_splits=5,
            shuffle=True,
            random_state=RANDOM_STATE
        )

        scores = cross_val_score(
            rf_pipeline,
            X_train_selected,
            y_train,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1
        )

        return scores.mean()

    study = optuna.create_study(direction="maximize")

    print(f"\nStarting Optuna hyperparameter tuning: {N_TRIALS} trials...")

    study.optimize(
        objective_rf,
        n_trials=N_TRIALS
    )

    print("\nCompleted Optuna trials:", len(study.trials))
    print("Best CV RMSE:", -study.best_value)
    print("Best parameters:", study.best_params)

    best_params_pipeline = {
        f"model__{key}": value
        for key, value in study.best_params.items()
    }

    final_model = rf_pipeline.set_params(
        **best_params_pipeline
    )

    final_model.fit(
        X_train_selected,
        y_train
    )

    print("\nFinal optimized Random Forest model trained.")

    return final_model, final_features, study
