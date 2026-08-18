"""
predict.py — Entry point for inference.

Run from inside src/:
    cd src
    python predict.py

Loads a trained model and embedding database, then runs
predictions on random samples from the dataset, displaying
the predicted brand, model, visual generation and ground truth.
"""

import numpy as np
import torch

from config.paths    import RAW_DATA_DIR, MODEL_PATH, EMBEDDINGS_PATH
from config.settings import GENERATION_THRESHOLD

from data.dataset    import CarDataset
from data.transforms import eval_transform

from models.multitask_model import MultiTaskModel

from training.losses import denormalize_year

from inference.generation_discovery import (
    get_generation_for_year,
    format_generation,
)

from visualization.display import print_prediction, show_prediction

# =========================
# Device
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# =========================
# Dataset
# =========================

dataset = CarDataset(str(RAW_DATA_DIR), transform=eval_transform)

# =========================
# Load Model
# =========================

checkpoint = torch.load(MODEL_PATH, weights_only=False)

model = MultiTaskModel(
    checkpoint["num_brands"],
    checkpoint["num_models"],
).to(device)

model.load_state_dict(checkpoint["model_state"])
model.eval()

idx_to_brand = checkpoint["idx_to_brand"]
idx_to_model = checkpoint["idx_to_model"]
year_min     = checkpoint["year_min"]
year_max     = checkpoint["year_max"]

# =========================
# Load Embedding Database
# =========================

db            = torch.load(EMBEDDINGS_PATH, weights_only=False)
db_embeddings = db["embeddings"]
db_years      = np.array(db["years"])
db_models     = np.array(db["models"])

print(f"Embeddings loaded: {db_embeddings.shape}")

# =========================
# Prediction Pipeline
# =========================

def predict(idx: int):
    """
    Run inference on a single dataset sample.

    Args:
        idx (int): Sample index in the dataset.
    """

    image, (y_brand, y_model, y_year) = dataset[idx]
    image_tensor = image.unsqueeze(0).to(device)

    with torch.no_grad():
        pred_brand, pred_model, pred_year, _ = model(image_tensor)

    # =========================
    # Classification Predictions
    # =========================

    brand_idx  = pred_brand.argmax(1).item()
    model_idx  = pred_model.argmax(1).item()
    brand_conf = torch.softmax(pred_brand, dim=1)[0][brand_idx].item()
    model_conf = torch.softmax(pred_model, dim=1)[0][model_idx].item()

    # =========================
    # Year Prediction
    # Used only to locate the visual generation.
    # =========================

    year_pred_real = float(np.clip(
        denormalize_year(pred_year.item(), year_min, year_max),
        year_min,
        year_max
    ))

    # =========================
    # Visual Generation
    # =========================

    generation = get_generation_for_year(
        year_pred_real, model_idx,
        db_embeddings, db_years, db_models,
        gap_threshold=GENERATION_THRESHOLD,
    )

    # =========================
    # Build Output Dicts
    # =========================

    prediction = {
        "brand":      idx_to_brand[brand_idx],
        "brand_conf": brand_conf,
        "model":      idx_to_model[model_idx],
        "model_conf": model_conf,
        "generation": format_generation(generation),
    }

    ground_truth = {
        "brand": dataset.idx_to_brand[y_brand],
        "model": dataset.idx_to_model[y_model],
        "year":  int(y_year),
    }

    print_prediction(prediction, ground_truth)
    show_prediction(image, prediction, ground_truth)

# =========================
# Run Inference
# =========================

print("\nRunning inference...")

for _ in range(10):
    idx = np.random.randint(len(dataset))
    predict(idx)

print("\nInference completed successfully.")
