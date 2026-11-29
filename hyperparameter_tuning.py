
# ============================================================
# MOBILE USAGE ADDICTION PREDICTION
# HYPERPARAMETER TUNING USING OPTUNA
# ============================================================

import os
import warnings
import joblib
import optuna
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TARGET = "addiction_level"

# ------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------

DATA_PATH = "data/processed/cleaned_mobile_addiction_data.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}. Check your CSV location."
    )

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip().str.lower()

print("Dataset Shape:", df.shape)
print(df.head())

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' is missing.")

# ------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ------------------------------------------------------------

if {"time_on_social_media", "daily_usage_hours"}.issubset(df.columns):
    df["social_media_usage_ratio"] = (
        df["time_on_social_media"] / (df["daily_usage_hours"] + 1)
    )

if {"time_on_gaming", "daily_usage_hours"}.issubset(df.columns):
    df["gaming_usage_ratio"] = (
        df["time_on_gaming"] / (df["daily_usage_hours"] + 1)
    )

if {"weekend_usage_hours", "daily_usage_hours"}.issubset(df.columns):
    df["weekend_weekday_usage_ratio"] = (
        df["weekend_usage_hours"] / (df["daily_usage_hours"] + 1)
    )

if {"screen_time_before_bed", "daily_usage_hours"}.issubset(df.columns):
    df["night_screen_usage_ratio"] = (
        df["screen_time_before_bed"] / (df["daily_usage_hours"] + 1)
    )

if {"time_on_social_media", "time_on_gaming"}.issubset(df.columns):
    df["total_entertainment_hours"] = (
        df["time_on_social_media"] + df["time_on_gaming"]
    )

# ------------------------------------------------------------
# 3. SEPARATE FEATURES AND TARGET
# ------------------------------------------------------------

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET])

drop_columns = [TARGET]

if "name" in df.columns:
    drop_columns.append("name")

X = df.drop(columns=drop_columns)
y = df[TARGET]

X = X.dropna(axis=1, how="all")

feature_columns = X.columns.tolist()

# ------------------------------------------------------------
# 4. TRAIN TEST SPLIT
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# ------------------------------------------------------------
# 5. PREPROCESSING PIPELINE
# ------------------------------------------------------------

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# ------------------------------------------------------------
# 6. OPTUNA OBJECTIVE FUNCTION
# ------------------------------------------------------------

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

def objective(trial):

    params = {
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
            "max_features", ["sqrt", 1.0]
        )
    }

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **params
        ))
    ])

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error"
    )

    return -scores.mean()

# ------------------------------------------------------------
# 7. RUN OPTUNA STUDY
# ------------------------------------------------------------

study = optuna.create_study(
    direction="minimize",
    study_name="Mobile_Addiction_Hyperparameter_Tuning"
)

study.optimize(objective, n_trials=30)

print("\nBest Hyperparameters:")
print(study.best_params)

print("\nBest Cross Validation RMSE:")
print(study.best_value)

# ------------------------------------------------------------
# 8. TRAIN FINAL MODEL
# ------------------------------------------------------------

best_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **study.best_params
    ))
])

best_model.fit(X_train, y_train)

# ------------------------------------------------------------
# 9. MODEL EVALUATION
# ------------------------------------------------------------

y_pred = best_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nFINAL MODEL PERFORMANCE")
print("-----------------------")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# ------------------------------------------------------------
# 10. SAVE BEST MODEL
# ------------------------------------------------------------

os.makedirs("models", exist_ok=True)

model_artifact = {
    "model": best_model,
    "feature_columns": feature_columns,
    "target": TARGET
}

joblib.dump(
    model_artifact,
    "models/best_mobile_addiction_model.pkl"
)

print("\nBest model saved successfully!")
print("Location: models/best_mobile_addiction_model.pkl")
