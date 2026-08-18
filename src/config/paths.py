from pathlib import Path

# =========================
# Project Root
# Resolves to Car-Multi-Task-CNN/ regardless of where
# the script is executed from inside src/.
# =========================

ROOT_DIR = Path(__file__).resolve().parents[2]

# =========================
# Data
# =========================

DATA_DIR     = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

# =========================
# Models
# =========================

MODELS_DIR      = ROOT_DIR / "models"
MODEL_PATH      = MODELS_DIR / "model_multitask.pth"
EMBEDDINGS_PATH = MODELS_DIR / "embeddings_db.pth"

# =========================
# Assets
# =========================

ASSETS_DIR = ROOT_DIR / "assets"

# Create models/ directory if it doesn't exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
