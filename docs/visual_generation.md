# Visual Generation Discovery

## The Problem

Predicting the exact year a car was made from a photo is often impossible.
Many models keep the same exterior design for three, four, or five years.
If you train a model to predict the year and it says 2014 when the real
answer is 2012, that might not be wrong in any meaningful sense — the car
looks the same both years.

A single-year output doesn't capture this. A range does.

---

## The Idea

Instead of returning a year, the system returns a **visual generation**: the
set of years during which a given model shared the same exterior design,
as inferred from the embedding space.

The key word is "inferred". No one manually labeled these generations.
The algorithm discovers them by looking at how similar the average embeddings
of consecutive years are for each model.

---

## How It Works

### Step 1 — Compute year centroids

For each model in the embedding database, group all embeddings by year and
compute the average (centroid) for each one:

```python
centroid[year] = mean(embeddings where model == M and year == Y)
```

Years with fewer than `GENERATION_MIN_SAMPLES` images (currently 5) are
skipped. With only one or two samples, the centroid is not representative
enough to be useful.

### Step 2 — Compare consecutive years

Compute cosine similarity between the centroids of consecutive years:

```python
sim = cosine_similarity(centroid[year_i], centroid[year_i+1])
```

### Step 3 — Group by threshold

If similarity is above `GENERATION_THRESHOLD` (0.97), the two years look
similar enough to belong to the same visual generation. If it drops below,
that's treated as a potential design change and a new generation starts.

The output is a list of groups, for example:

```
[[2011, 2012, 2013, 2014], [2015, 2016, 2017]]
```

### Step 4 — Match to the prediction

The year head gives a rough year estimate. That estimate is used only to
find which generation it falls into. The generation range — not the raw
year — is what gets returned.

---

## Parameters

Both parameters live in `config/settings.py`:

| Parameter | Value | What it does |
|---|---|---|
| `GENERATION_THRESHOLD` | 0.97 | Similarity cutoff between consecutive years |
| `GENERATION_MIN_SAMPLES` | 5 | Minimum images per year to include its centroid |

The threshold was found empirically. 0.97 worked well for separating clear
redesigns while keeping visually identical years together. Lower values
tend to merge too many years; higher values split things that shouldn't be
split.

---

## Output Examples

These are real examples from running predict.py on the test set:

```
Model: ford super duty f 250
Visual generation: 2011 - 2016  |  Real year: 2014  ✓

Model: mercedes benz e class
Visual generation: 2011 - 2013  |  Real year: 2012  ✓

Model: volkswagen jetta
Visual generation: 2011 - 2014  |  Real year: 2011  ✓

Model: dodge charger
Visual generation: 2016 - 2017  |  Real year: 2017  ✓

Model: toyota tacoma
Visual generation: 2011 - 2015  |  Real year: 2017  ✗
(the 2016-2017 redesign has few samples in the dataset)
```

The last example is a real failure case worth keeping here. The algorithm
is only as good as the dataset coverage — if a redesign year has very few
images, the centroid won't reflect the new design well enough.

---

## What This Is and Isn't

The groups produced by this algorithm reflect visual similarity in the
embedding space. They often align with real manufacturer design generations,
but that's not guaranteed. A "generation" here means "years that the model
learned to represent similarly" — not an official product cycle.

---

## Implementation

The full algorithm is in `src/inference/generation_discovery.py`:

- `build_visual_generations()` — builds the generation list for a model
- `get_generation_for_year()` — returns the generation matching a predicted year
- `format_generation()` — converts the list to a display string like "2011 - 2016"
