# Architecture

The model is a multi-task CNN built on EfficientNet-B2. One backbone, four
outputs. The idea is that brand, model, year, and visual appearance are all
related — so it makes more sense to learn them together than separately.

```
Input Image (224×224×3)
        │
        ▼
┌─────────────────────────┐
│     EfficientNet-B2     │  ← fully fine-tuned
│     (feature extractor) │
└────────────┬────────────┘
             │  1408-dim feature vector
    ┌────────┼────────┬──────────┐
    ▼        ▼        ▼          ▼
 Brand     Model    Year      L2 Norm
 Head      Head     Head      (embedding)
    │        │        │          │
 Logits   Logits  [0, 1]    unit vector
```

---

## Backbone

EfficientNet-B2 pretrained on ImageNet. The original classifier is replaced
with `nn.Identity()` to get the raw feature vector before any classification.
That 1408-dimensional vector is what all four heads receive.

The full backbone is fine-tuned from the start — no frozen layers.

---

## Task Heads

### Brand Head

```python
nn.Linear(1408, num_brands)
```

Simple linear layer. Trained with CrossEntropyLoss and label smoothing of 0.05.

### Model Head

```python
nn.Linear(1408, num_models)
```

Same structure as the brand head.

### Year Head

```python
nn.Sequential(
    nn.Linear(1408, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 1),
    nn.Sigmoid()
)
```

The Sigmoid constrains output to [0, 1], which maps to the year range after
denormalization. The extra hidden layer gives the head a bit more capacity
than a single linear layer, which helped with year regression specifically.
Dropout(0.3) is there to prevent the head from overfitting when the backbone
already carries most of the signal.

### Embedding

```python
F.normalize(features, p=2, dim=1)
```

The backbone features L2-normalized to unit vectors. Not a separate head —
just a normalization of the same feature vector that feeds the other heads.
These get stored in `models/embeddings_db.pth` after training and are used
for visual generation discovery at inference time.

---

## Parameter Count

These are approximate. The brand and model head sizes depend on the dataset.

| Component | Parameters |
|---|---|
| EfficientNet-B2 backbone | ~7.7M |
| Brand head | ~60K (42 brands × 1408) |
| Model head | ~455K (323 models × 1408) |
| Year head | ~181K |
| **Total** | **~8.4M** |

---

## Checkpoint Format

When training finishes, the model is saved to `models/model_multitask.pth`
as a dictionary. Everything needed to reload the model at inference time is
included — so you don't need the original dataset to run predictions.

```python
{
    "model_state":  state_dict,
    "num_brands":   int,
    "num_models":   int,
    "idx_to_brand": dict,   # index → brand name
    "idx_to_model": dict,   # index → model name
    "year_min":     float,
    "year_max":     float,
}
```
