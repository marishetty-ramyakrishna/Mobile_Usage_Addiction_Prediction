
import pandas as pd
import numpy as np


def create_features(df):

    df = df.copy()

    # Common denominator (exact Sprint 3 logic)
    denominator = df["daily_usage_hours"].replace(0, np.nan) + 1

    # 1. Social media usage ratio
    df["social_media_usage_ratio"] = (
        df["time_on_social_media"] / denominator
    )

    # 2. Gaming usage ratio
    df["gaming_usage_ratio"] = (
        df["time_on_gaming"] / denominator
    )

    # 3. Weekend to weekday usage ratio
    df["weekend_weekday_usage_ratio"] = (
        df["weekend_usage_hours"] / denominator
    )

    # 4. Night screen usage ratio
    df["night_screen_usage_ratio"] = (
        df["screen_time_before_bed"] / denominator
    )

    # 5. Total entertainment hours
    df["total_entertainment_hours"] = (
        df["time_on_social_media"]
        + df["time_on_gaming"]
    )

    print("Feature engineering completed.")
    print("New features created:")
    print([
        "social_media_usage_ratio",
        "gaming_usage_ratio",
        "weekend_weekday_usage_ratio",
        "night_screen_usage_ratio",
        "total_entertainment_hours"
    ])

    return df


if __name__ == "__main__":

    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]

    data_path = (
        project_root
        / "data"
        / "processed"
        / "cleaned_mobile_addiction_data.csv"
    )

    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip().str.lower()

    df = create_features(df)

    print("\nUpdated dataset shape:", df.shape)
    print(df.head())


