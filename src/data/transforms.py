from torchvision import transforms

# =========================
# Training Transform
# Includes augmentation to improve generalization.
# =========================

train_transform = transforms.Compose([
    transforms.Resize((240, 240)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.ToTensor(),
])

# =========================
# Evaluation Transform
# No augmentation — deterministic output for val, test and inference.
# =========================

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
