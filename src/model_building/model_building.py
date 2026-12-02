
import numpy as np
import pandas as pd
import optuna

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import make_column_selector


RANDOM_STATE = 42
N_TRIALS = 20

CV = KFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)


# --------------------------------------------------
# 1. FEATURE SELECTION TRANSFORMER
# --------------------------------------------------

class FeatureSelector(BaseEstimator, TransformerMixin):

    def fit(self, X, y):

        numeric_features = X.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_features = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        if not numeric_features:
            raise ValueError("No numerical features available.")

        if len(numeric_features) > 1:

            correlation_matrix = X[numeric_features].corr()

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
            raise ValueError("No numerical features remain.")

        imputer = SimpleImputer(strategy="median")

        X_imputed = pd.DataFrame(
            imputer.fit_transform(X[selected_numeric]),
            columns=selected_numeric,
            index=X.index
        )

        importance_model = RandomForestRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=1
        )

        importance_model.fit(X_imputed, y)

        importance_df = pd.DataFrame({
            "Feature": selected_numeric,
            "Importance": importance_model.feature_importances_
        }).sort_values(
            "Importance",
            ascending=False
        )

        n_to_select = min(10, len(selected_numeric))

        rfe = RFE(
            estimator=LinearRegression(),
            n_features_to_select=n_to_select
        )

        rfe.fit(X_imputed, y)

        rfe_features = [
            feature
            for feature, selected in zip(
                selected_numeric,
                rfe.support_
            )
            if selected
        ]

        self.selected_features_ = (
            rfe_features + categorical_features
        )

        self.feature_importance_ = importance_df
        self.high_corr_features_ = high_corr_features

        return self

    def transform(self, X):

        return X[self.selected_features_].copy()


# --------------------------------------------------
# 2. PREPROCESSING PIPELINE
# --------------------------------------------------

def create_model_pipeline(model):

    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numerical_transformer,
                make_column_selector(dtype_include=np.number)
            ),
            (
                "cat",
                categorical_transformer,
                make_column_selector(
                    dtype_include=["object", "category", "bool"]
                )
            )
        ],
        remainder="drop"
    )

    pipeline = Pipeline(steps=[
        ("feature_selection", FeatureSelector()),
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipeline


# --------------------------------------------------
# 3. GENERIC OPTUNA TUNING
# --------------------------------------------------

def tune_model(
    model_name,
    model,
    X_train,
    y_train,
    search_space
):

    pipeline = create_model_pipeline(model)

    def objective(trial):

        params = search_space(trial)

        pipeline_params = {
            f"model__{key}": value
            for key, value in params.items()
        }

        current_pipeline = pipeline.set_params(
            **pipeline_params
        )

        scores = cross_val_score(
            current_pipeline,
            X_train,
            y_train,
            scoring="neg_root_mean_squared_error",
            cv=CV,
            n_jobs=-1,
            error_score="raise"
        )

        return scores.mean()

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE
        )
    )

    print(f"\nStarting Optuna tuning: {model_name}")

    study.optimize(
        objective,
        n_trials=N_TRIALS
    )

    best_params = {
        f"model__{key}": value
        for key, value in study.best_params.items()
    }

    best_pipeline = pipeline.set_params(**best_params)

    best_pipeline.fit(X_train, y_train)

    print(f"\n{model_name} tuning completed.")
    print("Best CV RMSE:", -study.best_value)
    print("Best parameters:", study.best_params)

    return best_pipeline, study


# --------------------------------------------------
# 4. DECISION TREE
# --------------------------------------------------

def tune_decision_tree(X_train, y_train):

    def search_space(trial):

        return {
            "max_depth": trial.suggest_int(
                "max_depth", 2, 30
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 30
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 15
            ),
            "max_features": trial.suggest_categorical(
                "max_features", [1.0, "sqrt", 0.8]
            )
        }

    return tune_model(
        "Decision_Tree",
        DecisionTreeRegressor(random_state=RANDOM_STATE),
        X_train,
        y_train,
        search_space
    )


# --------------------------------------------------
# 5. RANDOM FOREST
# --------------------------------------------------

def tune_random_forest(X_train, y_train):

    def search_space(trial):

        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 500, step=50
            ),
            "max_depth": trial.suggest_categorical(
                "max_depth", [None, 5, 10, 15, 20, 30]
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            "max_features": trial.suggest_categorical(
                "max_features", [1.0, "sqrt", 0.8]
            ),
            "bootstrap": trial.suggest_categorical(
                "bootstrap", [True, False]
            )
        }

    return tune_model(
        "Random_Forest_Optuna",
        RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=1
        ),
        X_train,
        y_train,
        search_space
    )


# --------------------------------------------------
# 6. GRADIENT BOOSTING
# --------------------------------------------------

def tune_gradient_boosting(X_train, y_train):

    def search_space(trial):

        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 50, 400
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 2, 8
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.6, 1.0
            )
        }

    return tune_model(
        "Gradient_Boosting",
        GradientBoostingRegressor(
            random_state=RANDOM_STATE
        ),
        X_train,
        y_train,
        search_space
    )


# --------------------------------------------------
# 7. SUPPORT VECTOR REGRESSION
# --------------------------------------------------

def tune_svr(X_train, y_train):

    def search_space(trial):

        return {
            "C": trial.suggest_float(
                "C", 0.1, 100, log=True
            ),
            "epsilon": trial.suggest_float(
                "epsilon", 0.01, 0.5
            ),
            "kernel": trial.suggest_categorical(
                "kernel", ["rbf", "linear"]
            ),
            "gamma": trial.suggest_categorical(
                "gamma", ["scale", "auto"]
            )
        }

    return tune_model(
        "SVR",
        SVR(),
        X_train,
        y_train,
        search_space
    )


# --------------------------------------------------
# 8. K-NEAREST NEIGHBORS
# --------------------------------------------------

def tune_knn(X_train, y_train):

    def search_space(trial):

        return {
            "n_neighbors": trial.suggest_int(
                "n_neighbors", 3, 30
            ),
            "weights": trial.suggest_categorical(
                "weights", ["uniform", "distance"]
            ),
            "p": trial.suggest_int(
                "p", 1, 2
            )
        }

    return tune_model(
        "KNN",
        KNeighborsRegressor(),
        X_train,
        y_train,
        search_space
    )


# --------------------------------------------------
# 9. RIDGE REGRESSION
# --------------------------------------------------

def tune_ridge(X_train, y_train):

    def search_space(trial):

        return {
            "alpha": trial.suggest_float(
                "alpha", 0.001, 100, log=True
            )
        }

    return tune_model(
        "Ridge",
        Ridge(),
        X_train,
        y_train,
        search_space
    )


# --------------------------------------------------
# 10. LASSO REGRESSION
# --------------------------------------------------

def tune_lasso(X_train, y_train):

    def search_space(trial):

        return {
            "alpha": trial.suggest_float(
                "alpha", 0.0001, 10, log=True
            )
        }

    return tune_model(
        "Lasso",
        Lasso(max_iter=20000),
        X_train,
        y_train,
        search_space
    )


# --------------------------------------------------
# 11. TRAIN AND COMPARE ALL MODELS
# --------------------------------------------------

def build_and_compare_models(X_train, y_train):

    models = {}
    studies = {}

    tuning_functions = {
        "Decision_Tree": tune_decision_tree,
        "Random_Forest_Optuna": tune_random_forest,
        "Gradient_Boosting": tune_gradient_boosting,
        "SVR": tune_svr,
        "KNN": tune_knn,
        "Ridge": tune_ridge,
        "Lasso": tune_lasso
    }

    # Linear Regression baseline
    linear_model = create_model_pipeline(
        LinearRegression()
    )

    linear_model.fit(X_train, y_train)

    models["Linear_Regression"] = linear_model

    # Tune the remaining seven models
    for model_name, tuning_function in tuning_functions.items():

        print("\n" + "=" * 60)
        print("OPTIMIZING:", model_name)
        print("=" * 60)

        model, study = tuning_function(
            X_train,
            y_train
        )

        models[model_name] = model
        studies[model_name] = study

    # Obtain the selected features from the fitted selector
    first_model = next(iter(models.values()))

    selector = first_model.named_steps["feature_selection"]

    print("\nSelected features:")
    print(selector.selected_features_)

    print("\nAll eight models have been trained.")

    # Return all original input columns because feature
    # selection now happens inside each fitted pipeline.
    input_features = X_train.columns.tolist()

    return models, input_features, studies
