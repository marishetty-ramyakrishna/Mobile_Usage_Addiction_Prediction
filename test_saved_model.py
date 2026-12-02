
from pathlib import Path
import joblib

# Project folder
project_root = Path(__file__).resolve().parent

# Saved SVR model path
model_path = project_root / "models" / "SVR.joblib"

print("Loading saved SVR model...")

# Load the saved model artifact
artifact = joblib.load(model_path)

# Extract the trained model pipeline
model = artifact["model"] if isinstance(artifact, dict) else artifact

print("\nModel loaded successfully!")
print("Model type:", type(model).__name__)

# Display selected features if available
if isinstance(artifact, dict):
    print("Selected features:", artifact.get("selected_features", []))
    print("Expected input features:", artifact.get("input_features", []))

print("\nSaved model verification completed!")
