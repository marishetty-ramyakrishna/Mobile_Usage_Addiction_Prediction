
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


TARGET = "addiction_level"
RANDOM_STATE = 42


def split_data(df):

    # Remove the name column
    df = df.drop(columns=["name"], errors="ignore")

    # Separate features and target
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    print("Data splitting completed.")
    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)

    return X_train, X_test, y_train, y_test


def create_preprocessor(X_train):

    # Identify numerical columns
    numerical_cols = X_train.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    # Identify categorical and Boolean columns
    categorical_cols = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Numerical preprocessing
    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols)
        ],
        remainder="drop"
    )

    print("\nPreprocessor created successfully.")
    print("Numerical columns:", numerical_cols)
    print("Categorical columns:", categorical_cols)

    return preprocessor
