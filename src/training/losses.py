import torch.nn as nn

from config.settings import LABEL_SMOOTHING, YEAR_LOSS_WEIGHT

# =========================
# Loss Functions
# =========================

classification_loss = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
year_loss           = nn.L1Loss()


def normalize_year(y, year_min: float, year_max: float):
    """
    Normalize a raw year value to the [0, 1] range.

    Args:
        y        (Tensor): Raw year values.
        year_min (float):  Minimum year in the dataset.
        year_max (float):  Maximum year in the dataset.

    Returns:
        Tensor: Normalized year in [0, 1].
    """
    return (y - year_min) / (year_max - year_min + 1e-8)


def denormalize_year(y_norm, year_min: float, year_max: float):
    """
    Convert a normalized year prediction back to a real year.

    Args:
        y_norm   (Tensor): Normalized year in [0, 1].
        year_min (float):  Minimum year in the dataset.
        year_max (float):  Maximum year in the dataset.

    Returns:
        Tensor: Year in its original scale.
    """
    return y_norm * (year_max - year_min + 1e-8) + year_min


def multitask_loss(pred_brand, pred_model, pred_year,
                   y_brand, y_model, y_year_norm):
    """
    Compute the combined multi-task loss.

    The total loss is the sum of:
        - Brand classification loss  (CrossEntropy)
        - Model classification loss  (CrossEntropy)
        - Year regression loss       (L1, normalized [0, 1])

    Args:
        pred_brand  (Tensor): Brand logits          (B, num_brands)
        pred_model  (Tensor): Model logits          (B, num_models)
        pred_year   (Tensor): Predicted year [0,1]  (B, 1)
        y_brand     (Tensor): Brand labels          (B,)
        y_model     (Tensor): Model labels          (B,)
        y_year_norm (Tensor): Normalized year       (B,)

    Returns:
        tuple: (total_loss, loss_brand, loss_model, loss_year)
    """

    loss_brand = classification_loss(pred_brand, y_brand)
    loss_model = classification_loss(pred_model, y_model)
    loss_year  = year_loss(pred_year.squeeze(), y_year_norm)

    total = loss_brand + loss_model + YEAR_LOSS_WEIGHT * loss_year

    return total, loss_brand, loss_model, loss_year
