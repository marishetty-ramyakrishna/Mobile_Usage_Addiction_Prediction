
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Mobile Addiction AI",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: linear-gradient(135deg, #f4f8fc 0%, #edf4f8 100%);
}

/* Main content width */
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Hero section */
.hero {
    background: linear-gradient(120deg, #102a43, #155e75, #0f766e);
    padding: 38px 40px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 10px 30px rgba(15, 50, 75, 0.16);
}

.hero h1 {
    color: white;
    font-size: 36px;
    font-weight: 750;
    margin-bottom: 10px;
}

.hero p {
    color: #d9edf2;
    font-size: 16px;
    margin-bottom: 0;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    color: #e0f2fe;
    padding: 7px 13px;
    border-radius: 30px;
    font-size: 12px;
    margin-bottom: 15px;
}

/* Section headings */
.section-heading {
    color: #123047;
    font-size: 22px;
    font-weight: 700;
    margin-top: 12px;
    margin-bottom: 5px;
}

.section-description {
    color: #64748b;
    font-size: 14px;
    margin-bottom: 18px;
}

/* Form styling */
div[data-testid="stForm"] {
    background: white;
    padding: 28px;
    border: 1px solid #e2e8f0;
    border-radius: 18px;
    box-shadow: 0 5px 20px rgba(15, 50, 75, 0.05);
}

/* Input labels */
div[data-testid="stWidgetLabel"] p {
    color: #334155;
    font-weight: 600;
    font-size: 14px;
}

/* Input fields */
div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] {
    border-radius: 10px;
}

/* Submit button */
div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(100deg, #0f766e, #0891b2);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 13px 25px;
    font-weight: 700;
    font-size: 16px;
    width: 100%;
    transition: 0.2s ease;
}

div[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(100deg, #115e59, #0e7490);
    color: white;
    transform: translateY(-2px);
}

/* Prediction result */
.result-card {
    background: linear-gradient(120deg, #0f766e, #0e7490);
    padding: 30px;
    border-radius: 20px;
    color: white;
    text-align: center;
    margin-top: 25px;
    box-shadow: 0 10px 25px rgba(15, 118, 110, 0.18);
}

.result-card h3 {
    color: #d1fae5;
    font-size: 17px;
    margin-bottom: 12px;
}

.result-card h1 {
    color: white;
    font-size: 48px;
    font-weight: 800;
    margin: 0;
}

.result-card p {
    color: #d9f5f0;
    font-size: 13px;
    margin-top: 10px;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    padding: 25px 0 5px 0;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. HERO SECTION
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">✦ MACHINE LEARNING PROJECT</div>
    <h1>📱 Mobile Usage Addiction Prediction</h1>
    <p>
        Understand mobile usage patterns and predict addiction
        levels using an optimized Gradient Boosting model.
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 4. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_ROOT / "models" / "Gradient_Boosting.joblib"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_mobile_addiction_data.csv"
)


# ============================================================
# 5. LOAD MODEL AND DATASET
# ============================================================

@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


@st.cache_data
def load_dataset(data_path):
    return pd.read_csv(data_path)


try:
    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH}")
        st.stop()

    if not DATA_PATH.exists():
        st.error(f"Dataset file not found: {DATA_PATH}")
        st.stop()

    artifact = load_model(str(MODEL_PATH))
    df = load_dataset(str(DATA_PATH))

    model = artifact["model"]
    input_features = artifact["input_features"]

except Exception as e:
    st.error(f"Unable to load the model or dataset: {e}")
    st.stop()


# ============================================================
# 6. INPUT FEATURE DEFINITIONS
# ============================================================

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

categorical_columns = [
    "gender",
    "location",
    "phone_usage_purpose"
]


# ============================================================
# 7. INPUT FORM
# ============================================================

st.markdown(
    '<div class="section-heading">Tell us about your mobile usage</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Enter the details below to generate your prediction.'
    '</div>',
    unsafe_allow_html=True
)

input_data = {}

with st.form("prediction_form"):

    # --------------------------------------------------------
    # PERSONAL PROFILE
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-heading">👤 Personal Profile</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    profile_columns = ["age", "gender", "location"]

    for i, column in enumerate(profile_columns):

        source_column = next(
            (c for c in df.columns if c.lower() == column.lower()),
            None
        )

        if source_column is None:
            st.error(f"Dataset column not found: {column}")
            st.stop()

        with (col1 if i % 2 == 0 else col2):

            if column in numeric_columns:
                input_data[column] = st.number_input(
                    column.replace("_", " ").title(),
                    min_value=float(df[source_column].min()),
                    max_value=float(df[source_column].max()),
                    value=float(df[source_column].median()),
                    step=1.0
                )
            else:
                choices = sorted(
                    df[source_column].dropna().unique().tolist()
                )

                input_data[column] = st.selectbox(
                    column.replace("_", " ").title(),
                    choices
                )

    # --------------------------------------------------------
    # MOBILE USAGE
    # --------------------------------------------------------

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">📱 Mobile Usage Patterns</div>',
        unsafe_allow_html=True
    )

    usage_columns = [
        "daily_usage_hours",
        "screen_time_before_bed",
        "phone_checks_per_day",
        "apps_used_daily",
        "time_on_social_media",
        "time_on_gaming",
        "time_on_education",
        "weekend_usage_hours"
    ]

    col1, col2 = st.columns(2)

    for i, column in enumerate(usage_columns):

        source_column = next(
            (c for c in df.columns if c.lower() == column.lower()),
            None
        )

        if source_column is None:
            st.error(f"Dataset column not found: {column}")
            st.stop()

        with (col1 if i % 2 == 0 else col2):

            input_data[column] = st.number_input(
                column.replace("_", " ").title(),
                min_value=float(df[source_column].min()),
                max_value=float(df[source_column].max()),
                value=float(df[source_column].median()),
                step=0.5
            )

    # --------------------------------------------------------
    # HEALTH AND WELLBEING
    # --------------------------------------------------------

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">🧠 Health & Wellbeing</div>',
        unsafe_allow_html=True
    )

    wellbeing_columns = [
        "sleep_hours",
        "interllectual_performance",
        "social_interactions",
        "exercise_hours",
        "anxiety_level",
        "depression_level",
        "self_esteem",
        "family_communication"
    ]

    col1, col2 = st.columns(2)

    for i, column in enumerate(wellbeing_columns):

        source_column = next(
            (c for c in df.columns if c.lower() == column.lower()),
            None
        )

        if source_column is None:
            st.error(f"Dataset column not found: {column}")
            st.stop()

        with (col1 if i % 2 == 0 else col2):

            input_data[column] = st.number_input(
                column.replace("_", " ").title(),
                min_value=float(df[source_column].min()),
                max_value=float(df[source_column].max()),
                value=float(df[source_column].median()),
                step=0.5
            )

    # --------------------------------------------------------
    # USAGE PURPOSE
    # --------------------------------------------------------

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">🎯 Mobile Usage Purpose</div>',
        unsafe_allow_html=True
    )

    source_column = next(
        (
            c for c in df.columns
            if c.lower() == "phone_usage_purpose"
        ),
        None
    )

    if source_column is None:
        st.error("Phone usage purpose column not found.")
        st.stop()

    choices = sorted(
        df[source_column].dropna().unique().tolist()
    )

    input_data["phone_usage_purpose"] = st.selectbox(
        "Main Purpose of Phone Usage",
        choices
    )

    # --------------------------------------------------------
    # SUBMIT
    # --------------------------------------------------------

    st.markdown("---")

    submitted = st.form_submit_button(
        "✨ Predict Addiction Level"
    )


# ============================================================
# 8. PREDICTION
# ============================================================

if submitted:

    try:

        input_df = pd.DataFrame([input_data])

        # Feature engineering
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

        # Check required features
        missing_features = [
            feature for feature in input_features
            if feature not in input_df.columns
        ]

        if missing_features:
            st.error(
                f"Missing input features: {missing_features}"
            )
            st.stop()

        # Arrange features in training order
        input_df = input_df[input_features]

        # Predict
        with st.spinner("Analyzing mobile usage patterns..."):
            prediction = float(
                np.clip(model.predict(input_df)[0], 1, 10)
            )

        # Display result
        st.markdown(f"""
        <div class="result-card">
            <h3>✨ Your Predicted Addiction Level</h3>
            <h1>{prediction:.2f}</h1>
            <p>Generated using the Gradient Boosting regression model</p>
        </div>
        """, unsafe_allow_html=True)

        st.success("Prediction generated successfully!")

        st.caption(
            "Note: This is a machine-learning estimate, "
            "not a medical diagnosis."
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ============================================================
# 9. FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    Built with Python, Streamlit and Machine Learning
    <br>
    Mobile Usage Addiction Prediction Project
</div>
""", unsafe_allow_html=True)
