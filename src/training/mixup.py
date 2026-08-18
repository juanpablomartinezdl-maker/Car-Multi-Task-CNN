import numpy as np
import torch

from config.settings import MIXUP_ALPHA


def mixup_data(x, y, alpha: float = MIXUP_ALPHA):
    """
    Apply MixUp augmentation to a batch.

    Generates a convex combination of two samples using a
    mixing coefficient lambda sampled from a Beta distribution.

    Args:
        x     (Tensor): Input image batch   (B, C, H, W).
        y     (Tensor): Corresponding labels (B,).
        alpha (float):  Beta distribution parameter.

    Returns:
        tuple: (mixed_x, y_a, y_b, lam)
    """

    lam   = np.random.beta(alpha, alpha) if alpha > 0 else 1
    index = torch.randperm(x.size(0)).to(x.device)

    mixed_x  = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam: float):
    """
    Compute the MixUp loss as a convex combination of two losses.

    Args:
        criterion: Loss function.
        pred:      Model predictions.
        y_a:       Labels for the first sample.
        y_b:       Labels for the second (shuffled) sample.
        lam:       Mixing coefficient.

    Returns:
        Tensor: Blended scalar loss.
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)
