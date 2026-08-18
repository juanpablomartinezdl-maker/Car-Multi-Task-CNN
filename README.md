# Car Multi-Task CNN

A multi-task convolutional neural network that identifies the brand, model,
and visual generation of a vehicle from a single photo. Built on EfficientNet-B2
with four simultaneous outputs: brand classification, model classification,
year regression, and L2-normalized embeddings for visual similarity search.

---

## Overview

Most vehicle recognition systems solve one task at a time. This project frames
it as a multi-task problem: a single backbone extracts shared visual features
that feed into separate heads for brand, model, and year prediction.

The most interesting part is the visual generation output. Instead of returning
a raw year, the system uses the embedding space to discover which years of a
given model look visually similar, and groups them into generations automatically.

---

## How It Works

```
image
  └── EfficientNet-B2 (shared backbone)
        ├── brand_head   → brand classification
        ├── model_head   → model classification
        ├── year_head    → year regression [0, 1]
        └── L2 normalize → embedding → visual generation discovery
```

The backbone is fully fine-tuned. Its output features are shared across all
four heads, so every task benefits from what the others learn.

---

## Dataset

The project uses
[The Car Connection Picture Dataset](https://github.com/nicolas-gervais/predicting-car-price-from-scraped-data/tree/master/picture-scraper).

| | |
|---|---|
| Total images | 64,467 |
| Brands | 42 |
| Models | 323 (as parsed by the current filename parser) |
| Year range | 1990 – 2020 |
| Split | 80% train / 10% val / 10% test |

Labels are extracted directly from image filenames, which follow the format
`brand_model_year_id.jpg`. The parser handles multi-word brands (Alfa Romeo,
Land Rover, Aston Martin) as a special case and skips files where no valid
year can be detected.

---

## Model

**Backbone:** EfficientNet-B2 pretrained on ImageNet. The classifier layer is
replaced with `nn.Identity()` to expose raw 1408-dimensional features.

**Brand head:** single `nn.Linear` layer trained with CrossEntropyLoss
(label smoothing 0.05).

**Model head:** same structure as the brand head.

**Year head:** two-layer MLP with ReLU, Dropout(0.3), and a Sigmoid output
that constrains the prediction to [0, 1]. The year is normalized to this range
before training and denormalized at inference time. This keeps the year loss
on the same scale as the classification losses.

**Embedding:** the backbone features are L2-normalized to unit vectors. These
are stored in a database and used for cosine similarity search during visual
generation discovery.

See [docs/architecture.md](docs/architecture.md) for full details.

---

## Training

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.0003 |
| Weight decay | 1e-4 |
| Batch size | 64 |
| Epochs | 15 |
| Seed | 17 |

**Losses:** CrossEntropyLoss with label smoothing for brand and model.
L1Loss for the year (on the normalized [0, 1] value). The total loss is
`loss_brand + loss_model + YEAR_LOSS_WEIGHT * loss_year`, where
`YEAR_LOSS_WEIGHT` is configurable in `config/settings.py` (currently 1.0).

**MixUp:** implemented in `training/mixup.py` but not currently connected
to the training loop. It's available for experimentation, but was left out
because mixing samples from very different years can interfere with the
year regression head.

**Scheduler:** ReduceLROnPlateau (factor=0.3, patience=2) monitoring
validation loss.

See [docs/methodology.md](docs/methodology.md) for the reasoning behind
these decisions.

---

## Visual Generation Discovery

This is the part I find most interesting about the project.

The model does not use a hardcoded table of vehicle generations. Instead, it
discovers them from the embedding space:

1. After training, embeddings are generated for the full dataset and stored
   in `models/embeddings_db.pth`.
2. At inference time, for the predicted model, the system computes a centroid
   embedding for each year by averaging all embeddings belonging to that year.
3. Consecutive year centroids are compared using cosine similarity.
4. If two consecutive years have similarity >= 0.97, they are grouped into
   the same visual generation. A significant drop is interpreted as a
   potential design change.
5. Years with fewer than 5 images are excluded to avoid unreliable centroids.

The result is a range like `2011 - 2016` instead of a single year like `2013`.

**Important:** this represents visual similarity within the embedding space,
not official manufacturer generations. The groupings depend entirely on the
dataset distribution and the quality of the learned embeddings.

See [docs/visual_generation.md](docs/visual_generation.md) for the full
algorithm description.

---

## Results

| Metric | Value |
|---|---|
| Model classification accuracy (test) | 97.08% |
| Year MAE (test) | TODO — update from final training run |
| Dataset size | 64,467 images |

Prediction example:

```
PREDICTION
Brand:  ford (97.55%)
Model:  super duty f 250 (97.37%)
Compatible visual generation: 2011 - 2016

GROUND TRUTH
Brand:  ford
Model:  super duty f 250
Year:   2014
```

See [docs/results.md](docs/results.md) for training curves and more examples.

---

## Project Structure

```
Car-Multi-Task-CNN/
├── src/
│   ├── train.py                      # training entry point
│   ├── predict.py                    # inference entry point
│   ├── config/
│   │   ├── settings.py               # all hyperparameters in one place
│   │   └── paths.py                  # all file paths relative to project root
│   ├── data/
│   │   ├── dataset.py                # CarDataset — parses filenames
│   │   ├── transforms.py             # train and eval transforms
│   │   └── dataloaders.py            # builds the three splits
│   ├── models/
│   │   └── multitask_model.py        # MultiTaskModel architecture
│   ├── training/
│   │   ├── losses.py                 # multitask loss + year normalization
│   │   ├── mixup.py                  # MixUp augmentation
│   │   └── embeddings.py             # builds the embedding database
│   ├── inference/
│   │   ├── generation_discovery.py   # visual generation algorithm
│   │   └── similarity.py             # cosine similarity search
│   └── visualization/
│       └── display.py                # console and matplotlib output
├── models/                           # saved weights — not tracked by git
│   ├── model_multitask.pth
│   └── embeddings_db.pth
├── data/
│   └── raw/                          # images — not tracked by git
├── scripts/
│   └── dataset_statistics.py         # dataset analysis
└── docs/
    ├── architecture.md
    ├── methodology.md
    ├── visual_generation.md
    └── results.md
```

---

## Installation

```bash
git clone https://github.com/your-username/Car-Multi-Task-CNN.git
cd Car-Multi-Task-CNN
pip install -r requirements.txt
```

Place the dataset images in `data/raw/` and the model weights in `models/`
before running anything.

---

## Usage

```bash
# Train the model
python src/train.py

# Run inference
python src/predict.py

# Analyze the dataset
python scripts/dataset_statistics.py
```

`train.py` and `predict.py` use `sys.path.insert` to resolve imports from
`src/`, so they can be run from any directory. `dataset_statistics.py` does
the same to import from `src/data/`.

---

## Documentation

| File | Contents |
|---|---|
| [architecture.md](docs/architecture.md) | Model structure, head details, parameter count |
| [methodology.md](docs/methodology.md) | Why multi-task, why normalized year, why embeddings |
| [visual_generation.md](docs/visual_generation.md) | Full algorithm description with examples |
| [results.md](docs/results.md) | Training curves, metrics, prediction examples |

---

## Limitations

- 131 model-year combinations have fewer than 5 images. These are excluded
  from visual generation computation but are still present in the training data,
  which can affect the quality of their predictions.
- The visual generation output reflects similarity in the embedding space, not
  official design generations. Results depend heavily on dataset coverage and
  distribution.
- Some model names in the dataset are ambiguous or inconsistently labeled,
  which affects the parser and the number of recognized models.
- The model was trained on a single dataset scraped from one source. Performance
  on images from different sources (different angles, resolutions, backgrounds)
  has not been evaluated.

---

## Future Improvements

- Evaluate per-class accuracy to identify which models the system struggles with.
- Handle rare model-year combinations more explicitly, either by filtering them
  out or by applying class-weighted loss.
- Experiment with a higher-capacity backbone (EfficientNet-B4 or B5) to see
  if it improves the embedding quality for generation discovery.
- Build a simple interface for running inference on arbitrary images, not just
  dataset samples.

---

## Author

Juan Pablo
Deep Learning / Machine Learning