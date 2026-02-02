import joblib
import json
import os
from datetime import datetime

REGISTRY_DIR = "models"

def register_model(model, metadata: dict):
    os.makedirs(REGISTRY_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = f"{REGISTRY_DIR}/model_{timestamp}.pkl"
    meta_path = f"{REGISTRY_DIR}/model_{timestamp}.json"

    joblib.dump(model, model_path)

    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Model saved to {model_path}")
    print(f"Metadata saved to {meta_path}")

    return model_path
