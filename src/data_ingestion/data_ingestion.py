
import pandas as pd
from pathlib import Path


def load_data():
    project_root = Path(__file__).resolve().parents[2]

    data_path = (
        project_root
        / "data"
        / "processed"
        / "cleaned_mobile_addiction_data.csv"
    )

    df = pd.read_csv(data_path)

    # Standardize column names
    df.columns = df.columns.str.strip().str.lower()

    # Verify target column
    if "addiction_level" not in df.columns:
        raise ValueError("Target column 'addiction_level' not found.")

    print("Data loaded successfully.")
    print("Dataset shape:", df.shape)

    return df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
