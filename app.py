
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path


# Page configuration
st.set_page_config(
    page_title="Mobile Addiction Prediction",
    page_icon="📱",
    layout="wide"
)

st.title("📱 Mobile Usage Addiction Prediction")
st.write("Predict mobile usage addiction level using an optimized Random Forest model.")

# Load trained model
PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "final_mobile_addiction_model_optuna.joblib"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_mobile_addiction_data.csv"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


artifact = load_model()
df = load_dataset()

model = artifact["model"]
selected_features = artifact["selected_features"]


# Prepare input form
st.subheader("Enter Mobile Usage Details")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    input_data = {}

    categorical_columns = [
        "gender",
        "location",
        "phone_usage_purpose"
    ]

    numeric_columns = [
        "age",
        "daily_usage_hours",
        "sleep_hours",
        "interllectual_performance",
        "social_interactions",
        "exercise_hours",
        "anxiety_level",
        "depression_level",
        "self_esteem",
        "screen_time_before_bed",
        "phone_checks_per_day",
        "apps_used_daily",
        "time_on_social_media",
        "time_on_gaming",
        "time_on_education",
        "family_communication",
        "weekend_usage_hours"
    ]

    for i, column in enumerate(numeric_columns):

        source_column = next(
            col for col in df.columns
            if col.lower() == column
        )

        minimum = float(df[source_column].min())
        maximum = float(df[source_column].max())
        default = float(df[source_column].median())

        with (col1 if i % 2 == 0 else col2):
            input_data[column] = st.number_input(
                column.replace("_", " ").title(),
                min_value=minimum,
                max_value=maximum,
                value=default
            )

    for column in categorical_columns:

        source_column = next(
            col for col in df.columns
            if col.lower() == column
        )

        choices = sorted(
            df[source_column].dropna().unique().tolist()
        )

        with (col1 if categorical_columns.index(column) % 2 == 0 else col2):
            input_data[column] = st.selectbox(
                column.replace("_", " ").title(),
                choices
            )

    submitted = st.form_submit_button(
        "Predict Addiction Level"
    )


# Prediction
if submitted:

    input_df = pd.DataFrame([input_data])

    # Feature engineering (same as training)
    denominator = (
        input_df["daily_usage_hours"].replace(0, np.nan) + 1
    )

    input_df["social_media_usage_ratio"] = (
        input_df["time_on_social_media"] / denominator
    )

    input_df["gaming_usage_ratio"] = (
        input_df["time_on_gaming"] / denominator
    )

    input_df["weekend_weekday_usage_ratio"] = (
        input_df["weekend_usage_hours"] / denominator
    )

    input_df["night_screen_usage_ratio"] = (
        input_df["screen_time_before_bed"] / denominator
    )

    input_df["total_entertainment_hours"] = (
        input_df["time_on_social_media"]
        + input_df["time_on_gaming"]
    )

    # Select exactly the features used during training
    input_df = input_df[selected_features]

    prediction = model.predict(input_df)[0]

    st.success("Prediction completed successfully!")

    st.metric(
        label="Predicted Addiction Level",
        value=f"{prediction:.2f}"
    )

    st.info(
        "This is a regression prediction of the addiction level."
    )
