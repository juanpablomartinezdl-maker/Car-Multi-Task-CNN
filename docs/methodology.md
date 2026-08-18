# Methodology

## Why Multi-Task

The original approach to this project was to train a single model to classify
vehicle models. That works, but it throws away a lot of useful structure in
the problem: brand and model are related, and the year tells you something
about the visual design era of the vehicle.

Multi-task learning lets the backbone learn from all three signals at once.
In practice, the brand and year tasks act as auxiliary supervision that helps
the backbone learn better visual features for model classification — and those
same features turn out to be useful for the embedding-based generation
discovery.

The alternative would be training separate models for each task, which would
be slower, heavier, and wouldn't produce the shared embedding space that the
visual generation algorithm depends on.

---

## Year as Regression, Not Classification

Treating year as a classification problem across ~30 classes would create
two issues. First, class imbalance: some years have hundreds of images per
model, others have two or three. Second, it would treat 2014 and 2015 as
completely unrelated categories, when visually they might be identical.

Regression handles both: the model learns that years are ordered and
continuous, and the loss scales naturally with how wrong the prediction is.

The year is normalized to [0, 1] before training. This is necessary because
raw year values (1990–2020) would produce a loss orders of magnitude larger
than the classification losses, which would dominate training. With
normalization, all three losses operate on similar scales. A Sigmoid
activation in the year head guarantees the output stays within [0, 1].

The same normalization is applied in both training and validation, so the
MAE metric is comparable across runs.

---

## Embeddings and Generation Discovery

This is the part of the project I find most interesting. After training, the
backbone has learned to encode the visual appearance of vehicles into a
1408-dimensional space. Cars that look the same — same design era, same
model — end up close together in that space.

The generation discovery algorithm exploits this: it computes a centroid
embedding per year for each model, then checks how similar consecutive years
are. If they're above a threshold, they're grouped into the same visual
generation. A significant drop in similarity suggests a design change.

The key insight is that no one had to label these generations manually. They
emerge from the structure of the embedding space.

See [visual_generation.md](visual_generation.md) for the full algorithm.

---

## Label Smoothing

CrossEntropyLoss with label_smoothing=0.05 prevents the model from becoming
too confident too quickly. This matters for the embedding quality: a model
that's overconfident tends to push embeddings toward extreme positions in
the space, which makes the cosine similarity comparisons used in generation
discovery less meaningful.

---

## Data Augmentation

Training uses RandomCrop (from 240 to 224), RandomHorizontalFlip, and
ColorJitter. These cover the most common sources of variation in car photos:
different crop framings, symmetric vehicles, and lighting differences.

MixUp is implemented in `training/mixup.py` but is not currently part of
the training loop. The issue is that mixing images from a 2010 car and a
2020 car produces a target year of ~2015, which doesn't correspond to any
real vehicle. For the classification heads MixUp works fine, but the
interaction with year regression made the results worse in early tests.
It's available if you want to experiment with it.
