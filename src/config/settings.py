# =========================
# Training
# =========================

BATCH_SIZE   = 64
EPOCHS       = 15
LR           = 0.0003
WEIGHT_DECAY = 1e-4
SEED         = 17

# =========================
# Loss
# =========================

LABEL_SMOOTHING  = 0.05
YEAR_LOSS_WEIGHT = 1.0

# =========================
# Mixup
# =========================

MIXUP_ALPHA = 0.4

# =========================
# Scheduler
# =========================

SCHEDULER_FACTOR   = 0.3
SCHEDULER_PATIENCE = 2

# =========================
# Dataset Split
# =========================

TRAIN_RATIO = 0.8
VAL_RATIO   = 0.1

# =========================
# Inference
# =========================

SIMILARITY_THRESHOLD   = 0.93
GENERATION_THRESHOLD   = 0.97
GENERATION_MIN_SAMPLES = 5

# =========================
# DataLoader
# =========================

NUM_WORKERS = 4
PIN_MEMORY = True