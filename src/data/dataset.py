import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# =========================
# Constants
# =========================

MULTI_WORD_BRANDS = {
    "alfa romeo",
    "land rover",
    "aston martin",
}


class CarDataset(Dataset):
    """
    Dataset for car recognition task.

    Extracts brand, model and year from image filenames
    structured as:

        brand_model_year.jpg

    Args:
        img_dir   (str):       Path to the image directory.
        transform (callable):  Optional torchvision transform.
    """

    def __init__(self, img_dir: str, transform=None):
        self.img_dir   = img_dir
        self.transform = transform

        self.files  = []
        self.brands = []
        self.models = []
        self.years  = []

        self._load_data()
        self._build_mappings()
        self._compute_stats()

    # =========================
    # Private Helpers
    # =========================

    def _clean_text(self, text: str) -> str:
        """Normalize text extracted from filenames."""
        return (
            text.lower()
            .replace("-", " ")
            .replace("_", " ")
            .strip()
        )

    # =========================
    # Data Loading
    # =========================

    def _load_data(self):
        """Parse all valid image files in img_dir."""

        for file in os.listdir(self.img_dir):

            if not file.lower().endswith(
                (".jpg", ".jpeg", ".png", ".webp")
            ):
                continue

            parts      = file.split("_")
            year_index = None

            for i, part in enumerate(parts):
                if (
                    part.isdigit()
                    and len(part) == 4
                    and 1980 <= int(part) <= 2025
                ):
                    year_index = i
                    break

            # Skip files without a valid year in their name
            if year_index is None:
                continue

            raw_brand = self._clean_text(" ".join(parts[:2]))

            if raw_brand in MULTI_WORD_BRANDS:
                brand = raw_brand
                model = self._clean_text(" ".join(parts[2:year_index]))
            else:
                brand = self._clean_text(parts[0])
                model = self._clean_text(" ".join(parts[1:year_index]))

            self.files.append(file)
            self.brands.append(brand)
            self.models.append(model)
            self.years.append(int(parts[year_index]))

    # =========================
    # Label Mappings
    # =========================

    def _build_mappings(self):
        """Build integer index mappings for brands and models."""

        self.brand_to_idx = {
            brand: idx
            for idx, brand in enumerate(sorted(set(self.brands)))
        }

        self.model_to_idx = {
            model: idx
            for idx, model in enumerate(sorted(set(self.models)))
        }

        self.idx_to_brand = {
            idx: brand for brand, idx in self.brand_to_idx.items()
        }

        self.idx_to_model = {
            idx: model for model, idx in self.model_to_idx.items()
        }

        self.brands = [self.brand_to_idx[b] for b in self.brands]
        self.models = [self.model_to_idx[m] for m in self.models]

    # =========================
    # Dataset Statistics
    # =========================

    def _compute_stats(self):
        """Compute year range and per-model year ranges."""

        self.years = np.array(self.years, dtype=np.float32)

        self.year_min = float(self.years.min())
        self.year_max = float(self.years.max())

        self.model_year_range = {}

        for model, year in zip(self.models, self.years):
            if model not in self.model_year_range:
                self.model_year_range[model] = [year, year]
            else:
                self.model_year_range[model][0] = min(
                    self.model_year_range[model][0], year
                )
                self.model_year_range[model][1] = max(
                    self.model_year_range[model][1], year
                )

    # =========================
    # Dataset Interface
    # =========================

    def __len__(self):
        """Return the total number of samples."""
        return len(self.files)

    def __getitem__(self, idx):
        """
        Return one (image, labels) sample.

        Returns:
            image  (Tensor): Transformed image.
            labels (tuple):  (brand_idx, model_idx, year_tensor)
        """
        img_path = os.path.join(self.img_dir, self.files[idx])
        image    = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, (
            self.brands[idx],
            self.models[idx],
            torch.tensor(self.years[idx], dtype=torch.float32),
        )
