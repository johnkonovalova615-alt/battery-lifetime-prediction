import joblib
from pathlib import Path

model_path = Path("model_artifacts/voting_ensemble_v1.pkl")
try:
    model = joblib.load(model_path)
    print("SUCCESS: Model loaded successfully.")
except Exception as e:
    print(f"FAILURE: {e}")
