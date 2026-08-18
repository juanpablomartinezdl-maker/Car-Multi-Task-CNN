import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights


class MultiTaskModel(nn.Module):
    """
    Multi-task CNN for vehicle recognition.

    Tasks:
        - Brand classification
        - Model classification
        - Year regression (visual generation estimation)
        - Embedding extraction for similarity search

    Args:
        num_brands (int): Number of unique vehicle brands.
        num_models (int): Number of unique vehicle models.
    """

    def __init__(self, num_brands: int, num_models: int):
        super().__init__()

        # =========================
        # Backbone (Feature Extractor)
        # =========================

        self.backbone = efficientnet_b2(weights=EfficientNet_B2_Weights.DEFAULT)

        in_features = self.backbone.classifier[1].in_features

        # Replace classifier with identity to extract raw features
        self.backbone.classifier = nn.Identity()

        # =========================
        # Task-Specific Heads
        # =========================

        # Brand classification head
        self.brand_head = nn.Linear(in_features, num_brands)

        # Model classification head
        self.model_head = nn.Linear(in_features, num_models)

        # Year regression head
        # Sigmoid output constrains prediction to [0, 1],
        # which is then denormalized to a real year at inference time.
        self.year_head = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Forward pass through backbone and all task heads.

        Args:
            x (Tensor): Input image batch of shape (B, 3, H, W).

        Returns:
            brand     (Tensor): Brand logits            (B, num_brands)
            model     (Tensor): Model logits            (B, num_models)
            year      (Tensor): Normalized year [0, 1]  (B, 1)
            embedding (Tensor): L2-normalized features  (B, D)
        """

        # Extract shared features from backbone
        features = self.backbone(x)

        # L2-normalized embedding for cosine similarity search
        embedding = F.normalize(features, p=2, dim=1)

        # Forward through each task head
        brand = self.brand_head(features)
        model = self.model_head(features)
        year  = self.year_head(features)

        return brand, model, year, embedding
