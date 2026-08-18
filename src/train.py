"""
train.py — Entry point for model training.

Run from inside src/:
    cd src
    python train.py

Orchestrates the full training pipeline:
    1. DataLoader creation
    2. Model instantiation
    3. Optimizer and scheduler setup
    4. Train / validation loop
    5. Test evaluation
    6. Model checkpoint saving
    7. Embedding database generation
"""

import torch
import torch.nn as nn
import numpy as np

from config.settings     import EPOCHS, LR, WEIGHT_DECAY, SEED, SCHEDULER_FACTOR, SCHEDULER_PATIENCE
from config.paths        import RAW_DATA_DIR, MODEL_PATH
from data.dataloaders    import build_dataloaders
from models.multitask_model import MultiTaskModel
from training.losses     import multitask_loss, normalize_year, denormalize_year
from training.embeddings import build_embeddings

torch.backends.cudnn.benchmark = True
torch.manual_seed(SEED)

# =========================
# Device
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# =========================
# Data
# =========================

train_loader, val_loader, test_loader, dataset = build_dataloaders(str(RAW_DATA_DIR))

YEAR_MIN = dataset.year_min
YEAR_MAX = dataset.year_max

# =========================
# Model
# =========================

num_brands = len(dataset.brand_to_idx)
num_models = len(dataset.model_to_idx)

model = MultiTaskModel(num_brands, num_models).to(device)

# Fine-tune the full backbone
for param in model.backbone.parameters():
    param.requires_grad = True

# =========================
# Optimizer & Scheduler
# =========================

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=SCHEDULER_FACTOR,
    patience=SCHEDULER_PATIENCE,
)

# =========================
# Train Loop
# =========================

def train_epoch(loader, epoch: int):

    model.train()

    train_size    = len(loader.dataset)
    num_batches   = len(loader)
    total_loss    = 0
    total_correct = 0
    total_mae     = 0

    print(f"\n Epoch {epoch} - Training")

    for batch, (X, (y_brand, y_model, y_year)) in enumerate(loader):

        X       = X.to(device)
        y_brand = y_brand.to(device)
        y_model = y_model.to(device)

        # Normalize year to [0, 1] before passing to the model
        y_year_norm = normalize_year(y_year.float(), YEAR_MIN, YEAR_MAX).to(device)

        pred_brand, pred_model, pred_year, _ = model(X)

        loss, *_ = multitask_loss(
            pred_brand, pred_model, pred_year,
            y_brand, y_model, y_year_norm
        )

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Metrics
        total_loss    += loss.item()
        total_correct += (pred_model.argmax(1) == y_model).float().sum().item()

        pred_year_real = denormalize_year(pred_year.squeeze().detach(), YEAR_MIN, YEAR_MAX)
        mae_batch      = (pred_year_real - y_year.float().to(device)).abs().mean().item()
        total_mae     += mae_batch

        if batch % 50 == 0:
            current = batch * X.size(0)
            print(
                f"    Batch {batch:>4d} | Loss: {loss.item():>6f} | "
                f"MAE year: {mae_batch:.1f} yrs | [{current:>5d}/{train_size}]"
            )

    avg_loss = total_loss    / num_batches
    accuracy = total_correct / train_size
    avg_mae  = total_mae     / num_batches

    print(f"\n    Train Accuracy:  {100 * accuracy:.2f}%")
    print(f"    Train Loss:      {avg_loss:.6f}")
    print(f"    Train MAE year:  {avg_mae:.2f} yrs")

    return accuracy, avg_loss

# =========================
# Validation Loop
# =========================

def val_epoch(loader):

    model.eval()

    val_size      = len(loader.dataset)
    num_batches   = len(loader)
    total_loss    = 0
    total_correct = 0
    total_mae     = 0

    print("\nValidation")

    with torch.no_grad():
        for X, (y_brand, y_model, y_year) in loader:

            X       = X.to(device)
            y_brand = y_brand.to(device)
            y_model = y_model.to(device)

            y_year_norm = normalize_year(y_year.float(), YEAR_MIN, YEAR_MAX).to(device)

            pred_brand, pred_model, pred_year, _ = model(X)

            loss, *_ = multitask_loss(
                pred_brand, pred_model, pred_year,
                y_brand, y_model, y_year_norm
            )

            total_loss    += loss.item()
            total_correct += (pred_model.argmax(1) == y_model).float().sum().item()

            pred_year_real = denormalize_year(pred_year.squeeze(), YEAR_MIN, YEAR_MAX)
            mae_batch      = (pred_year_real - y_year.float().to(device)).abs().mean().item()
            total_mae     += mae_batch

    avg_loss = total_loss    / num_batches
    accuracy = total_correct / val_size
    avg_mae  = total_mae     / num_batches

    print(f"    Val Accuracy:  {100 * accuracy:.2f}%")
    print(f"    Val Loss:      {avg_loss:.6f}")
    print(f"    Val MAE year:  {avg_mae:.2f} yrs")

    return accuracy, avg_loss

# =========================
# Training
# =========================

for epoch in range(1, EPOCHS + 1):
    train_acc, train_loss = train_epoch(train_loader, epoch)
    val_acc,   val_loss   = val_epoch(val_loader)
    scheduler.step(val_loss)

# =========================
# Test Evaluation
# =========================

model.eval()

correct   = 0
total     = 0
mae_total = 0

with torch.no_grad():
    for images, (_, y_model, y_year) in test_loader:

        images  = images.to(device)
        y_model = y_model.to(device)

        _, pred_model, pred_year, _ = model(images)

        _, predicted = torch.max(pred_model, 1)
        total       += y_model.size(0)
        correct     += (predicted == y_model).sum().item()

        pred_real  = denormalize_year(pred_year.squeeze(), YEAR_MIN, YEAR_MAX)
        mae_total += (pred_real - y_year.float().to(device)).abs().sum().item()

print(f"\nTest Accuracy: {100 * correct / total:.2f}%")
print(f"Test MAE year: {mae_total / total:.2f} yrs")

# =========================
# Save Model Checkpoint
# =========================

torch.save(
    {
        "model_state":  model.state_dict(),
        "num_brands":   num_brands,
        "num_models":   num_models,
        "idx_to_brand": dataset.idx_to_brand,
        "idx_to_model": dataset.idx_to_model,
        "year_min":     YEAR_MIN,
        "year_max":     YEAR_MAX,
    },
    MODEL_PATH,
)

print(f"Model saved → {MODEL_PATH}")

# =========================
# Build Embedding Database
# =========================

build_embeddings(model, dataset, device)
