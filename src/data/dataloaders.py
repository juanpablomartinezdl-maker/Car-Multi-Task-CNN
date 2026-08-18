import torch
from torch.utils.data import DataLoader, Subset
from data.dataset import CarDataset
from data.transforms import train_transform, eval_transform

from config.settings import (
    BATCH_SIZE,
    TRAIN_RATIO,
    VAL_RATIO,
    SEED,
    NUM_WORKERS,
    PIN_MEMORY,
)


def build_dataloaders(data_path: str):
    """
    Build train, validation and test DataLoaders.

    Two independent datasets are created:

    - Training dataset uses data augmentation.
    - Validation and test datasets use deterministic transforms.

    The same image indices are shared between both datasets,
    ensuring identical dataset splits while allowing different
    preprocessing pipelines.

    Args:
        data_path (str): Path to the raw image directory.

    Returns:
        tuple:
            (
                train_loader,
                val_loader,
                test_loader,
                train_dataset
            )
    """

    torch.manual_seed(SEED)

    # =========================
    # Datasets
    # =========================

    train_dataset = CarDataset(
        data_path,
        transform=train_transform,
    )

    eval_dataset = CarDataset(
        data_path,
        transform=eval_transform,
    )

    # =========================
    # Dataset Split
    # =========================

    dataset_size = len(train_dataset)

    train_size = int(TRAIN_RATIO * dataset_size)
    val_size = int(VAL_RATIO * dataset_size)
    test_size = dataset_size - train_size - val_size

    indices = torch.randperm(dataset_size).tolist()

    train_indices = indices[:train_size]

    val_indices = indices[
        train_size:
        train_size + val_size
    ]

    test_indices = indices[
        train_size + val_size:
    ]

    train_subset = Subset(
        train_dataset,
        train_indices,
    )

    val_subset = Subset(
        eval_dataset,
        val_indices,
    )

    test_subset = Subset(
        eval_dataset,
        test_indices,
    )

    # =========================
    # DataLoaders
    # =========================

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    test_loader = DataLoader(
        test_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        train_dataset,
    )