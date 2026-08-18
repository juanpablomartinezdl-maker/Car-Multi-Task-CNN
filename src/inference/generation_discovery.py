import numpy as np
import torch
import torch.nn.functional as F

from config.settings import GENERATION_THRESHOLD, GENERATION_MIN_SAMPLES


def build_visual_generations(model_idx: int,
                              db_embeddings, db_years, db_models,
                              gap_threshold: float = GENERATION_THRESHOLD,
                              min_samples: int     = GENERATION_MIN_SAMPLES):
    """
    Build visual generations for a given vehicle model.

    For each model, the average embedding per year is computed.
    Consecutive years whose cosine similarity is greater than or
    equal to gap_threshold are grouped into the same visual
    generation. A significant similarity drop indicates a new
    design generation.

    Years with fewer than min_samples images are excluded to
    avoid unreliable centroids.

    Args:
        model_idx     (int):    Index of the target vehicle model.
        db_embeddings (Tensor): Full embedding database  (N, D).
        db_years      (array):  Year labels              (N,).
        db_models     (array):  Model index labels       (N,).
        gap_threshold (float):  Minimum cosine similarity to
                                consider two years the same design.
        min_samples   (int):    Minimum images per year to include.

    Returns:
        List[List[int]]: Grouped years by visual generation.

    Example:
        [[2014, 2015],
         [2016, 2017, 2018],
         [2019, 2020]]
    """

    model_mask  = db_models == model_idx
    years = db_years[model_mask]
    embs  = db_embeddings[model_mask]

    unique_years = sorted(np.unique(years))

    # Keep only years with enough samples
    unique_years = [
        y for y in unique_years
        if np.sum(years == y) >= min_samples
    ]

    if len(unique_years) == 0:
        return []

    # =========================
    # Compute Year Centroids
    # =========================

    year_centroids = {}

    for y in unique_years:
        idxs = np.where(years == y)[0]
        year_centroids[y] = embs[idxs].mean(dim=0)

    # =========================
    # Group by Embedding Similarity
    # =========================

    generations = [[unique_years[0]]]

    for i in range(1, len(unique_years)):
        prev_year = unique_years[i - 1]
        curr_year = unique_years[i]

        sim = F.cosine_similarity(
            year_centroids[prev_year].unsqueeze(0),
            year_centroids[curr_year].unsqueeze(0),
        ).item()

        if sim >= gap_threshold:
            # Same vehicle design
            generations[-1].append(curr_year)
        else:
            # New design generation
            generations.append([curr_year])

    return generations


def get_generation_for_year(year_pred: float, model_idx: int,
                             db_embeddings, db_years, db_models,
                             gap_threshold: float = GENERATION_THRESHOLD):
    """
    Return the visual generation that contains the predicted year.

    If the predicted year is not present in the database,
    the generation with the closest available year is returned.

    Args:
        year_pred     (float):  Denormalized predicted year.
        model_idx     (int):    Index of the predicted vehicle model.
        db_embeddings (Tensor): Full embedding database.
        db_years      (array):  Year labels.
        db_models     (array):  Model index labels.
        gap_threshold (float):  Similarity threshold for grouping.

    Returns:
        List[int] or None: Years belonging to the matched generation.
    """

    generations = build_visual_generations(
        model_idx, db_embeddings, db_years, db_models, gap_threshold
    )

    if not generations:
        return None

    year_int = int(round(year_pred))

    # Search for the generation containing the predicted year
    for gen in generations:
        if year_int in gen:
            return gen

    # Fallback: return the generation with the closest year
    closest_gen, closest_dist = None, float("inf")

    for gen in generations:
        for y in gen:
            dist = abs(y - year_int)
            if dist < closest_dist:
                closest_dist = dist
                closest_gen  = gen

    return closest_gen


def format_generation(generation) -> str:
    """
    Convert a generation list to a human-readable string.

    Examples:
        [2014, 2015, 2016]  →  "2014 - 2016"
        [2014, 2016]        →  "2014, 2016"
        [2017]              →  "2017"
        None                →  "Insufficient data"

    Args:
        generation (List[int] or None): Years in the generation.

    Returns:
        str: Formatted generation string.
    """

    if not generation:
        return "Insufficient data"

    gen = sorted(int(y) for y in generation)

    if len(gen) == 1:
        return str(gen[0])

    # Continuous range
    if gen[-1] - gen[0] + 1 == len(gen):
        return f"{gen[0]} - {gen[-1]}"

    # Non-continuous (gaps present)
    return ", ".join(str(y) for y in gen)
