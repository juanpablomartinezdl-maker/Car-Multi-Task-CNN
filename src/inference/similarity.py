import numpy as np
import torch
import torch.nn.functional as F

from config.settings import SIMILARITY_THRESHOLD


def get_similar_years(query_emb, query_model_idx: int,
                      db_embeddings, db_years, db_models,
                      threshold: float = SIMILARITY_THRESHOLD):
    """
    Find years in the database with high cosine similarity
    to the query embedding, filtered by vehicle model.

    Args:
        query_emb       (Tensor): Query embedding       (1, D).
        query_model_idx (int):    Predicted model index.
        db_embeddings   (Tensor): Full embedding DB     (N, D).
        db_years        (array):  Year labels           (N,).
        db_models       (array):  Model index labels    (N,).
        threshold       (float):  Minimum cosine similarity.

    Returns:
        np.ndarray: Unique years above the similarity threshold.
    """

    query_emb = query_emb.cpu()
    query_rep = query_emb.repeat(db_embeddings.size(0), 1)

    sims = F.cosine_similarity(query_rep, db_embeddings, dim=1).numpy()

    # Filter by predicted model
    mask_model  = db_models == query_model_idx
    sims_model  = sims[mask_model]
    years_model = db_years[mask_model]

    return np.unique(years_model[sims_model > threshold])
