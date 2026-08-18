"""
scripts/dataset_statistics.py

Analyze the dataset and report:
    - Rare model-year combinations (fewer than 5 samples)
    - General dataset summary

Run from the project root:
    python scripts/dataset_statistics.py
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.dataset import CarDataset

# =========================
# Configuration
# =========================

DATA_PATH   = Path(__file__).resolve().parents[1] / "data" / "raw"
MIN_SAMPLES = 5

# =========================
# Load Dataset
# =========================

dataset = CarDataset(str(DATA_PATH))

# =========================
# Rare Model-Year Combinations
# =========================

model_year_counts = Counter(
    (dataset.idx_to_model[m], int(y))
    for m, y in zip(dataset.models, dataset.years)
)

rare = [(k, v) for k, v in model_year_counts.items() if v < MIN_SAMPLES]

print(f"\n🔎 Rare model-year combinations (< {MIN_SAMPLES} samples): {len(rare)}")

for (model, year), count in sorted(rare)[:30]:
    print(f"  - {model} {year}: {count} samples")

# =========================
# General Statistics
# =========================

print("\n📊 Dataset Summary")
print(f"  Total images:   {len(dataset)}")
print(f"  Unique brands:  {len(dataset.brand_to_idx)}")
print(f"  Unique models:  {len(dataset.model_to_idx)}")
print(f"  Year range:     {int(dataset.year_min)} - {int(dataset.year_max)}")
