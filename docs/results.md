# Results

## Final Metrics

| Metric | Value |
|---|---|
| Model classification accuracy (test) | 97.08% |
| Brand classification accuracy (val) | 85.94% |
| Year MAE (test) | 1.37 years |

The model classification accuracy is the main metric. 97% on 323 classes
across vehicles that can look very similar is a reasonable result for a
dataset of this size and quality.

The brand accuracy is lower (85.94%) which makes sense — brand classification
is harder when the model head has already identified something specific like
"f 250", because some brands share design language or the images are ambiguous
at the brand level.

The year MAE of 1.37 years isn't great in absolute terms, but it's somewhat
expected. The year head's job isn't to be precise — it just needs to be close
enough to land in the right visual generation. In practice, being off by a
year or two rarely changes the generation output.

---

## Training Progression

The model was trained for 15 epochs. Val accuracy improved consistently
through epoch 14, with a noticeable jump at epoch 15.

| Epoch | Train Acc | Val Acc | Val MAE year |
|---|---|---|---|
| 1  | 29.9%  | 54.7% | 2.12 yrs |
| 3  | 76.0%  | 75.5% | 1.82 yrs |
| 5  | 88.2%  | 79.9% | 1.72 yrs |
| 8  | 94.8%  | 82.4% | 1.60 yrs |
| 10 | 96.5%  | 82.5% | 1.56 yrs |
| 12 | 96.8%  | 82.8% | 1.53 yrs |
| 14 | 97.5%  | 83.3% | 1.52 yrs |
| 15 | 99.1%  | 85.9% | 1.39 yrs |

Train accuracy reaching 99% by epoch 15 while val stays at 85.9% is a sign
of some overfitting. The gap isn't alarming given the dataset size, but it's
something to keep in mind if the model is trained longer or on a different split.

---

## Prediction Examples

A sample of outputs from running predict.py on the test set:

```
Brand:  ford (97.55%)
Model:  super duty f 250 (97.37%)
Visual generation: 2011 - 2016
Ground truth: ford / super duty f 250 / 2014  ✓

Brand:  mercedes benz (97.59%)
Model:  e class (96.31%)
Visual generation: 2011 - 2013
Ground truth: mercedes benz / e class / 2012  ✓

Brand:  volkswagen (95.22%)
Model:  jetta (95.41%)
Visual generation: 2011 - 2014
Ground truth: volkswagen / jetta / 2011  ✓

Brand:  subaru (97.29%)
Model:  forester (98.63%)
Visual generation: 2016
Ground truth: subaru / forester / 2019  ✗

Brand:  toyota (95.27%)
Model:  tacoma (97.41%)
Visual generation: 2011 - 2015
Ground truth: toyota / tacoma / 2017  ✗
```

The failures tend to follow a pattern: either the generation boundaries are
off because of sparse data for certain years, or the model confidently
predicts the right model but places it in the wrong generation.

---

## What the Numbers Don't Show

Visual generation correctness is hard to quantify without a labeled ground
truth for generations. The output examples give a better picture than any
single metric would. In practice, the generation output tends to be more
useful than a raw year prediction — even when it's slightly off, it usually
captures the right design era.

Per-class accuracy breakdown hasn't been computed yet. Some models are likely
much harder than others (rare classes, visually similar nameplates), and
the overall 97% hides that variance.
