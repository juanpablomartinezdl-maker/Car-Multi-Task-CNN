import torch
from torch.utils.data import DataLoader

from config.settings import BATCH_SIZE
from config.paths    import EMBEDDINGS_PATH


def build_embeddings(model, dataset, device):
    """
    Generate L2-normalized embeddings for the full dataset
    and save them to disk for use during inference.

    Args:
        model   (nn.Module):  Trained model in eval mode.
        dataset (Dataset):    Full dataset (no split applied).
        device:               torch.device (cuda / cpu).
    """

    print("\nGenerating embedding database...")

    model.eval()

    loader = DataLoader(dataset, batch_size=BATCH_SIZE)

    all_embeddings = []
    all_years      = []
    all_models     = []

    with torch.no_grad():
        for images, (_, y_model, y_year) in loader:

            images = images.to(device)
            _, _, _, emb = model(images)

            all_embeddings.append(emb.cpu())
            all_years.extend(y_year.cpu().numpy().astype(int))
            all_models.extend(y_model.cpu().numpy())

    all_embeddings = torch.cat(all_embeddings, dim=0)

    torch.save(
        {
            "embeddings": all_embeddings,
            "years":      all_years,
            "models":     all_models,
        },
        EMBEDDINGS_PATH,
    )

    print(f"Embeddings saved → {EMBEDDINGS_PATH}")
    print(f"Shape: {all_embeddings.shape}")
