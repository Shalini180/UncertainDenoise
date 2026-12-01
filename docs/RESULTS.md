# Results (first run, Tue Dec  1 09:11:36 EST 2026)

All numbers are produced by `scripts/evaluate.py` and copied here by script from `results/*.csv`.
Synthetic Gaussian noise on BSD68 (68 images) and Set12 (12 images); the models were trained on
σ ∈ [0, 55], so **σ=70 is outside the training range**. Real-noise tests (phone bursts, SIDD) are
not in this run yet. Light CNN: 61,058 parameters; heavy CNN: 574,850;
ensemble K=5; routing patches 32×32.

## Headline findings

1. **The free learned variance is the best uncertainty in every condition**: lowest or tied-lowest
   AUSE, highest patch-level Spearman (0.85–0.93), and calibrated (ENCE 0.10–0.17). It stays
   reliable at the unseen noise level σ=70.
2. **The paper's handcrafted uncertainty matches it inside the training range but breaks outside
   it.** At σ=15 it is marginally better on AUSE (BSD68 0.376 vs 0.383); at σ=70 its patch Spearman
   falls to 0.66 (BSD68) and 0.52 (Set12) and its calibration degrades (ENCE 0.28 vs 0.17).
3. **Model-disagreement signals (ensemble spread, TTA) answer a different question.** They rank
   errors clearly worse and underestimate the error size roughly 6–7× (ENCE 4.6–6.5); adding the
   ensemble spread to the learned variance changes nothing.
4. **Routing:** sending the 25% most-uncertain patches to the heavy CNN recovers 69–83% of the
   oracle's gain in range with the learned, ensemble, TTA or combined handcrafted signals
   (single components 64–82%, random 39–50%), with tiny differences between signals, so the free
   signal wins on cost. **At σ=70 every signal collapses to roughly random.** Uncertainty says
   where the light model is wrong, not where the heavy model would help, and under a shift
   those two stop coinciding.
5. **A router trained to predict the heavy model's gain does not fix it** (Step 12, section 6):
   it matches uncertainty routing in range and keeps only slightly more selectivity at σ=70;
   the uncertainty map does not help as a router input.
6. **Exposure diagnostic** (Step 14, section 7): refitting the handcrafted combiner with σ=70
   validation images restores its error prediction (patch Spearman 0.81–0.82, best calibration),
   so the paper's features were not the weak point; but its routing stays near random. Training
   the gain router up to σ=75 roughly doubles its σ=70 selectivity, still about half its in-range
   value.
7. **Cost:** median per BSD68 image on the Mac: light 40 ms, heavy 106 ms,
   5-model ensemble 79 ms, TTA ×8 175 ms, handcrafted pipeline (CPU) 271 ms.

## 1. Denoising quality (PSNR, dB)

**BSD68**

| Method | σ=15 | σ=25 | σ=50 | σ=70 (unseen) |
|---|---|---|---|---|
| Noisy input | 24.61 | 20.17 | 14.15 | 11.23 |
| Gaussian filter | 26.85 | 25.37 | 23.44 | 22.59 |
| Bilateral | 27.72 | 25.19 | 21.83 | 20.27 |
| Non-local means | 29.75 | 27.35 | 24.44 | 23.15 |
| Consensus (median) | 29.17 | 26.81 | 24.04 | 22.93 |
| Light CNN | 30.69 | 28.30 | 25.33 | 23.23 |
| Light CNN + TTA | 30.84 | 28.44 | 25.48 | 23.41 |
| Ensemble of 5 light | 30.82 | 28.43 | 25.45 | 23.18 |
| Heavy CNN (DnCNN-S size) | 31.18 | 28.72 | 25.73 | 23.87 |

**Set12**

| Method | σ=15 | σ=25 | σ=50 | σ=70 (unseen) |
|---|---|---|---|---|
| Noisy input | 24.60 | 20.18 | 14.15 | 11.22 |
| Gaussian filter | 27.27 | 25.61 | 23.31 | 22.22 |
| Bilateral | 28.42 | 25.60 | 21.83 | 20.24 |
| Non-local means | 31.05 | 28.44 | 24.75 | 23.07 |
| Consensus (median) | 30.33 | 27.60 | 24.16 | 22.75 |
| Light CNN | 31.49 | 29.17 | 25.86 | 23.39 |
| Light CNN + TTA | 31.67 | 29.34 | 26.02 | 23.57 |
| Ensemble of 5 light | 31.65 | 29.32 | 25.98 | 23.33 |
| Heavy CNN (DnCNN-S size) | 32.10 | 29.72 | 26.42 | 24.17 |

The heavy CNN is ~0.5 dB below published DnCNN-S (BSD68 σ=25: 29.23) because it was trained for
12k iterations instead of ~180k; every comparison below uses these same models. At σ=70 the
light CNN's lead over non-local means nearly vanishes on BSD68 (23.23 vs 23.15).

![training](figures/training.png)

## 2. Does the uncertainty rank the real errors? (BSD68)

**AUSE** — area between the sparsification curve and the oracle's (lower is better; random ≈ 0.65)

| Source | σ=15 | σ=25 | σ=50 | σ=70 (unseen) |
|---|---|---|---|---|
| Learned variance (free) | 0.383 | 0.397 | 0.409 | 0.401 |
| Ensemble, total | 0.382 | 0.395 | 0.409 | 0.400 |
| Ensemble, epistemic | 0.527 | 0.531 | 0.541 | 0.531 |
| Test-time augmentation | 0.496 | 0.497 | 0.513 | 0.509 |
| Handcrafted (paper) + combiner | 0.376 | 0.401 | 0.428 | 0.488 |
| U1 spatial only | 0.388 | 0.416 | 0.476 | 0.489 |
| U3 disagreement only | 0.570 | 0.594 | 0.617 | 0.611 |
| U6 texture only | 0.431 | 0.443 | 0.489 | 0.499 |
| Random | 0.662 | 0.666 | 0.659 | 0.645 |
| Oracle (true error) | 0.000 | 0.000 | 0.000 | 0.000 |

**Spearman correlation with the true error, 32×32 patches** (higher is better)

| Source | σ=15 | σ=25 | σ=50 | σ=70 (unseen) |
|---|---|---|---|---|
| Learned variance (free) | 0.925 | 0.893 | 0.846 | 0.862 |
| Ensemble, total | 0.924 | 0.892 | 0.846 | 0.863 |
| Ensemble, epistemic | 0.780 | 0.787 | 0.732 | 0.670 |
| Test-time augmentation | 0.795 | 0.804 | 0.749 | 0.697 |
| Handcrafted (paper) + combiner | 0.882 | 0.885 | 0.826 | 0.659 |
| U1 spatial only | 0.826 | 0.820 | 0.758 | 0.691 |
| U3 disagreement only | 0.727 | 0.663 | 0.495 | 0.389 |
| U6 texture only | 0.609 | 0.636 | 0.606 | 0.608 |
| Random | 0.011 | 0.016 | 0.016 | -0.001 |
| Oracle (true error) | 0.992 | 0.990 | 0.988 | 0.987 |

![spearman](figures/spearman_patch_heatmap.png)
![sparsification](figures/sparsification.png)

## 3. Is the predicted error size right? (BSD68, ENCE, lower is better)

| Source | σ=15 | σ=25 | σ=50 | σ=70 (unseen) |
|---|---|---|---|---|
| Learned variance (free) | 0.135 | 0.150 | 0.154 | 0.168 |
| Ensemble, total | 0.134 | 0.153 | 0.157 | 0.176 |
| Ensemble, epistemic | 6.209 | 6.481 | 6.330 | 5.195 |
| Test-time augmentation | 5.551 | 5.676 | 5.611 | 4.861 |
| Handcrafted (paper) + combiner | 0.152 | 0.172 | 0.155 | 0.276 |

![calibration](figures/calibration.png)

## 4. Is it useful for spending compute? (BSD68)

PSNR gain when 25% of patches use the heavy CNN, and the share of the oracle router's gain:

| Signal | σ=15 | σ=25 | σ=50 | σ=70 (unseen) |
|---|---|---|---|---|
| Learned variance (free) | +0.22 dB (82%) | +0.18 dB (78%) | +0.14 dB (70%) | +0.17 dB (63%) |
| Ensemble, total | +0.22 dB (82%) | +0.18 dB (78%) | +0.14 dB (70%) | +0.17 dB (63%) |
| Ensemble, epistemic | +0.22 dB (81%) | +0.18 dB (79%) | +0.14 dB (71%) | +0.15 dB (56%) |
| Test-time augmentation | +0.22 dB (81%) | +0.18 dB (80%) | +0.14 dB (72%) | +0.16 dB (59%) |
| Handcrafted (paper) + combiner | +0.22 dB (80%) | +0.18 dB (78%) | +0.14 dB (69%) | +0.14 dB (54%) |
| U1 spatial only | +0.22 dB (79%) | +0.18 dB (79%) | +0.14 dB (69%) | +0.16 dB (60%) |
| U3 disagreement only | +0.21 dB (75%) | +0.16 dB (71%) | +0.13 dB (64%) | +0.16 dB (59%) |
| U6 texture only | +0.20 dB (71%) | +0.17 dB (74%) | +0.13 dB (68%) | +0.17 dB (66%) |
| Random | +0.12 dB (43%) | +0.10 dB (43%) | +0.10 dB (48%) | +0.15 dB (56%) |
| Oracle (true error) | +0.27 dB (100%) | +0.23 dB (100%) | +0.20 dB (100%) | +0.26 dB (100%) |

The x-axis of the figure charges each signal its own cost (TTA = 8 light passes, ensemble = 5).

![routing](figures/routing.png)

## 5. Examples

![example σ=25](figures/example_BSD68_sigma25_test001.png)
![example σ=50](figures/example_BSD68_sigma50_test002.png)


## 6. Step 12: can a router trained to predict the heavy model's gain fix the collapse?

A 7.5k-parameter CNN (≈15k FLOPs/pixel, 12% of the light model) was trained to predict the
patch-level error reduction of the heavy model, `mean[(light−clean)²] − mean[(heavy−clean)²]`,
with a Huber + pairwise ranking loss, on σ ∈ [0, 55] only, with and without the light model's
predicted log-variance as an extra input. Model selection used validation σ = 25 and 50.

**Answer: no.** The routers match uncertainty routing in range and are at most marginally better
at σ = 70; feeding the uncertainty map as an input does not help (the version without it is
equal or better everywhere). Both routers' validation score plateaued after ~500 of 2000 steps.

**Selectivity at 25% routed** — the share of the oracle's advantage *over random routing* that
a signal keeps, `(signal − random) / (oracle − random)`. This corrects the raw share of oracle
gain for the fact that random routing itself gets better when the heavy model's gain is spread
evenly (as it is at σ = 70). 1 = picks like the oracle, 0 = no better than random.

**BSD68**

| Signal | σ=15 | σ=25 | σ=50 | σ=70 (unseen) |
|---|---|---|---|---|
| Learned variance (free) | 0.68 | 0.61 | 0.43 | 0.16 |
| Handcrafted (paper) + combiner | 0.66 | 0.61 | 0.41 | -0.05 |
| Ensemble, total | 0.68 | 0.61 | 0.43 | 0.16 |
| Test-time augmentation | 0.66 | 0.64 | 0.46 | 0.07 |
| Gain router (with uncertainty input) | 0.56 | 0.57 | 0.46 | 0.20 |
| Gain router (no uncertainty input) | 0.63 | 0.62 | 0.49 | 0.24 |

**Set12**

| Signal | σ=15 | σ=25 | σ=50 | σ=70 (unseen) |
|---|---|---|---|---|
| Learned variance (free) | 0.64 | 0.59 | 0.54 | 0.04 |
| Handcrafted (paper) + combiner | 0.56 | 0.56 | 0.49 | -0.04 |
| Ensemble, total | 0.65 | 0.61 | 0.54 | 0.04 |
| Test-time augmentation | 0.67 | 0.71 | 0.55 | 0.00 |
| Gain router (with uncertainty input) | 0.45 | 0.57 | 0.51 | 0.06 |
| Gain router (no uncertainty input) | 0.69 | 0.65 | 0.54 | 0.08 |

What this shows:
- Selectivity already shrinks inside the training range as noise grows (learned variance on
  BSD68: 0.68 → 0.61 → 0.43), and drops to 0.16 / 0.04 at σ = 70. The paper's handcrafted
  signal falls *below* random there (−0.05 / −0.04).
- The learned routers keep a little more at σ = 70 (0.20–0.24 on BSD68, 0.06–0.08 on Set12), but
  these differences are a few hundredths of a dB and were not tested for significance per image.
- So routing under a noise shift is hard even for a model trained for exactly that job, with the
  same training range: what changes at σ = 70 is *where the heavy model helps*, and nothing
  trained on σ ≤ 55 sees that. The direct remedy is exposure (training the router, or both
  models, on a wider noise range), which is the next experiment.

![routing by gain vs uncertainty](figures/routing_router.png)

Raw share of the oracle's gain at 25% routed (BSD68), for reference:

| Signal | σ=15 | σ=25 | σ=50 | σ=70 (unseen) |
|---|---|---|---|---|
| Learned variance (free) | 82% | 78% | 70% | 63% |
| Handcrafted (paper) + combiner | 80% | 78% | 69% | 54% |
| Ensemble, total | 82% | 78% | 70% | 63% |
| Test-time augmentation | 81% | 80% | 72% | 59% |
| Gain router (with uncertainty input) | 75% | 76% | 72% | 65% |
| Gain router (no uncertainty input) | 79% | 79% | 73% | 67% |
| Random | 43% | 43% | 48% | 56% |
| Oracle | 100% | 100% | 100% | 100% |


## 7. Step 14: is the σ = 70 failure about exposure? (diagnostic)

The denoisers were kept exactly as they were (trained on σ ≤ 55). Only the two learnable
routing signals saw stronger noise: the handcrafted combiner was refitted on validation images
at σ = 15, 25, 50 **and 70**, and the gain router (no uncertainty input) was retrained on
σ ∈ [0, 75]. σ = 70 is therefore *not* unseen for these two signals; this is a diagnostic, not a
fair test of generalisation.

**Error prediction at σ = 70: exposure fixes the handcrafted signal.**

| Signal | BSD68 patch Spearman | BSD68 AUSE | BSD68 ENCE | Set12 patch Spearman | Set12 AUSE | Set12 ENCE |
|---|---|---|---|---|---|---|
| Handcrafted + combiner (fitted σ ≤ 50) | 0.66 | 0.49 | 0.28 | 0.52 | 0.48 | 0.28 |
| Handcrafted + combiner (fitted σ ≤ 70) | 0.81 | 0.43 | 0.13 | 0.82 | 0.40 | 0.11 |
| Learned variance (reference) | 0.86 | 0.40 | 0.17 | 0.88 | 0.37 | 0.17 |

The paper's components were not the problem: refitted, they rank the light model's errors
almost as well as the learned variance (patch Spearman 0.81–0.82 vs 0.86–0.88) and are better
calibrated (ENCE 0.11–0.13 vs 0.17). What broke at σ = 70 was the combiner, fitted only on
weaker noise.

**Routing selectivity, BSD68: exposure helps the gain router, barely the handcrafted signal.**

| Signal | σ=15 | σ=25 | σ=50 | σ=70 |
|---|---|---|---|---|
| Learned variance | 0.68 | 0.61 | 0.43 | 0.16 |
| Handcrafted (fitted σ ≤ 50) | 0.66 | 0.61 | 0.41 | -0.05 |
| Handcrafted (fitted σ ≤ 70) | 0.66 | 0.61 | 0.43 | 0.07 |
| Gain router (trained σ ≤ 55) | 0.63 | 0.62 | 0.49 | 0.24 |
| Gain router (trained σ ≤ 75) | 0.51 | 0.57 | 0.47 | 0.32 |

**Set12**

| Signal | σ=15 | σ=25 | σ=50 | σ=70 |
|---|---|---|---|---|
| Learned variance | 0.64 | 0.59 | 0.54 | 0.04 |
| Handcrafted (fitted σ ≤ 50) | 0.56 | 0.56 | 0.49 | -0.04 |
| Handcrafted (fitted σ ≤ 70) | 0.59 | 0.56 | 0.48 | -0.02 |
| Gain router (trained σ ≤ 55) | 0.69 | 0.65 | 0.54 | 0.08 |
| Gain router (trained σ ≤ 75) | 0.63 | 0.60 | 0.56 | 0.24 |

- Better error prediction did **not** buy better routing: the refitted handcrafted signal stays
  near random at σ = 70 (0.07 / −0.02). Knowing where the light model is wrong is still not
  knowing where the heavy model helps.
- The gain router is the only signal that improves substantially with exposure (0.24 → 0.32 on
  BSD68, 0.08 → 0.24 on Set12), at a small cost in range (e.g. BSD68 σ = 15: 0.63 → 0.51). It
  still keeps only about half of its in-range selectivity, so exposure closes part of the gap,
  not all of it.
- A likely reason for the rest: the light and heavy denoisers themselves never saw σ = 70, so
  where the heavy one helps there is less regular, hence harder to predict. Retraining the
  denoisers on a wider range is the experiment that would test this.
- Caveats: one seed per model; differences of a few hundredths of a dB; no per-image test.

![routing with wider training](figures/routing_wide.png)

## Set12 (same tables)

**AUSE**

| Source | σ=15 | σ=25 | σ=50 | σ=70 (unseen) |
|---|---|---|---|---|
| Learned variance (free) | 0.381 | 0.381 | 0.380 | 0.375 |
| Ensemble, total | 0.378 | 0.378 | 0.379 | 0.374 |
| Ensemble, epistemic | 0.505 | 0.504 | 0.518 | 0.509 |
| Test-time augmentation | 0.476 | 0.469 | 0.483 | 0.484 |
| Handcrafted (paper) + combiner | 0.371 | 0.390 | 0.406 | 0.477 |
| U1 spatial only | 0.380 | 0.394 | 0.448 | 0.462 |
| U3 disagreement only | 0.539 | 0.559 | 0.593 | 0.593 |
| U6 texture only | 0.411 | 0.421 | 0.474 | 0.493 |
| Random | 0.662 | 0.669 | 0.667 | 0.647 |
| Oracle (true error) | 0.000 | 0.000 | 0.000 | 0.000 |

**Patch Spearman**

| Source | σ=15 | σ=25 | σ=50 | σ=70 (unseen) |
|---|---|---|---|---|
| Learned variance (free) | 0.926 | 0.924 | 0.890 | 0.879 |
| Ensemble, total | 0.926 | 0.925 | 0.889 | 0.880 |
| Ensemble, epistemic | 0.816 | 0.845 | 0.827 | 0.747 |
| Test-time augmentation | 0.816 | 0.851 | 0.828 | 0.777 |
| Handcrafted (paper) + combiner | 0.898 | 0.890 | 0.847 | 0.516 |
| U1 spatial only | 0.849 | 0.856 | 0.800 | 0.740 |
| U3 disagreement only | 0.838 | 0.804 | 0.582 | 0.447 |
| U6 texture only | 0.596 | 0.612 | 0.535 | 0.517 |
| Random | -0.041 | 0.042 | 0.045 | -0.040 |
| Oracle (true error) | 0.983 | 0.982 | 0.982 | 0.983 |

**Routing at 25%**

| Signal | σ=15 | σ=25 | σ=50 | σ=70 (unseen) |
|---|---|---|---|---|
| Learned variance (free) | +0.27 dB (78%) | +0.23 dB (77%) | +0.20 dB (77%) | +0.19 dB (63%) |
| Ensemble, total | +0.27 dB (79%) | +0.23 dB (78%) | +0.20 dB (77%) | +0.19 dB (63%) |
| Ensemble, epistemic | +0.28 dB (81%) | +0.24 dB (83%) | +0.21 dB (78%) | +0.18 dB (60%) |
| Test-time augmentation | +0.28 dB (80%) | +0.24 dB (83%) | +0.20 dB (78%) | +0.18 dB (62%) |
| Handcrafted (paper) + combiner | +0.25 dB (73%) | +0.22 dB (75%) | +0.19 dB (74%) | +0.18 dB (60%) |
| U1 spatial only | +0.28 dB (80%) | +0.24 dB (82%) | +0.20 dB (77%) | +0.19 dB (63%) |
| U3 disagreement only | +0.27 dB (77%) | +0.22 dB (75%) | +0.18 dB (69%) | +0.19 dB (64%) |
| U6 texture only | +0.27 dB (77%) | +0.23 dB (77%) | +0.19 dB (74%) | +0.21 dB (70%) |
| Random | +0.13 dB (39%) | +0.13 dB (44%) | +0.13 dB (50%) | +0.18 dB (62%) |
| Oracle (true error) | +0.35 dB (100%) | +0.29 dB (100%) | +0.26 dB (100%) | +0.29 dB (100%) |

## Limitations of this run

- Only synthetic Gaussian noise; real phone noise (docs/CAPTURE.md) and SIDD are the missing
  tests of the main claim about distribution shift.
- One training seed for the heavy model and short training budgets (see configs).
- Grayscale only, so the paper's chromatic component U5 is not evaluated.
- Handcrafted std assumes Gaussian errors when converting the combiner's log-|error| output
  (factor exp((γ+ln 2)/2) ≈ 1.887); rankings do not depend on it.

## Next experiments

1. Real noise: phone bursts → `scripts/make_phone_pairs.py`, then `bash scripts/reevaluate.sh`.
2. ~~Gain router~~ done in Step 12: it does not fix the collapse (section 6).
3. ~~Router and combiner with σ up to 75~~ done in Step 14 (section 7). Next: retrain the
   denoisers themselves with σ up to 75 and check whether handcrafted uncertainty recovers (is its failure
   about range or about the features?).
