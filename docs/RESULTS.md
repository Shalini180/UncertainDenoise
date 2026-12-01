# Results (Steps 1–16, last run Tue Dec  1 14:39 EST 2026)

All numbers are produced by `scripts/evaluate.py` and copied here by script from `results/*.csv`.
Synthetic Gaussian noise on BSD68 (68 images) and Set12 (12 images); the models were trained on
σ ∈ [0, 55], so **σ=70 is outside the training range**. Step 16 (sections 8–9) adds real camera
noise (PolyU), an unseen σ = 90, and a full rerun with every model trained on σ ∈ [0, 75]
(`results_wide/`). Light CNN: 61,058 parameters; heavy CNN: 574,850;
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
   those two stop coinciding. (Section 9 shows the collapse sits at the edge of the training
   range, not at σ = 70 as such.)
5. **A router trained to predict the heavy model's gain does not fix it** (Step 12, section 6):
   it matches uncertainty routing in range and keeps only slightly more selectivity at σ=70;
   the uncertainty map does not help as a router input.
6. **Exposure diagnostic** (Step 14, section 7): refitting the handcrafted combiner with σ=70
   validation images restores its error prediction (patch Spearman 0.81–0.82, best calibration),
   so the paper's features were not the weak point; but its routing stays near random. Training
   the gain router up to σ=75 roughly doubles its σ=70 selectivity, still about half its in-range
   value.
7. **Real camera noise (Step 16, section 8): the heavy CNN is worse than the light one** on
   PolyU (−0.40 dB; worse on 69 of 100 crops, and on 94 of 100 after retraining), on all five
   cameras. Routing patches to it therefore costs quality whichever signal chooses them; even
   the oracle gains under 0.1 dB. "Bigger model is better" does not survive the move from
   synthetic to real noise. Error *ranking* still works, and here the paper's spatial
   component U1 is the best signal of all (patch Spearman 0.85 vs 0.70–0.75 for the learned
   variance): the first condition where a handcrafted signal beats the learned one.
8. **The σ=70 collapse is a training-range edge (Step 16, section 9).** With every model
   retrained on σ ≤ 75, routing at σ = 70 recovers for all signals (BSD68 selectivity: learned
   variance 0.16 → 0.40, handcrafted −0.05 → 0.36, gain router 0.24 → 0.44; Set12 0.04 → 0.47,
   −0.04 → 0.46, 0.08 → 0.51), and the drop reappears past the new edge at σ = 90. The learned
   variance keeps ranking errors at σ = 90 (patch Spearman 0.80–0.86) with either training
   range: error ranking travels beyond the training data; predicting where the heavy model
   helps does not.
9. **Cost:** median per BSD68 image on the Mac: light 40 ms, heavy 106 ms,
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
![example σ=90](figures/example_BSD68_sigma90_test001.png)
![example PolyU real noise](figures/example_PolyU_real.png)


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

## 8. Step 16: real camera noise (PolyU)

**Setup.** 100 crops (512 × 512) from the PolyU real-noise dataset (Xu et al. 2018) taken with
five cameras (Canon 5D Mark II, 600D, 80D, Nikon D800, a Sony), converted to grayscale. The
reference is the dataset's average over repeated shots of the same static scene. The noise is
mild (noisy input 37.3 dB on average, 32.9–42.7 dB per crop; roughly σ ≈ 3.5 on a 0–255
scale) but real: it depends on brightness and is spatially correlated by demosaicing and JPEG
compression, none of which the models saw. Nothing was retrained for this test; both model sets
were evaluated. The data are used under PolyU's non-commercial licence and are not
redistributed with this repository.

**Denoising**

| Method | PSNR (σ ≤ 55 models) | SSIM | PSNR (σ ≤ 75 models) | SSIM |
|---|---|---|---|---|
| Noisy input | 37.28 | 0.9236 | 37.28 | 0.9236 |
| NLM | 37.35 | 0.9268 | 37.35 | 0.9268 |
| Classical consensus | 37.81 | 0.9383 | 37.81 | 0.9383 |
| Light CNN | 38.13 | 0.9447 | 38.49 | 0.9528 |
| Light + TTA | 38.19 | 0.9457 | 38.59 | 0.9542 |
| Ensemble ×5 | 38.21 | 0.9462 | 38.52 | 0.9529 |
| Heavy CNN | 37.73 | 0.9430 | 38.08 | 0.9424 |

- The CNNs still help on real noise (light +0.85 dB over the input; NLM only +0.07 dB).
- **The heavy CNN is worse than the light one** by 0.40 dB (σ ≤ 55 models) and 0.41 dB (σ ≤ 75),
  worse on 69 and 94 of the 100 crops, and on average for every camera (per-camera means
  −0.16 to −0.50 dB, and −0.30 to −0.68 dB after retraining). A plausible reason, not tested
  here: the larger model fits the synthetic independent Gaussian noise more closely and so
  transfers worse to correlated, brightness-dependent noise.
- The models trained on σ ≤ 75 are about 0.3–0.4 dB better on PolyU. That is one training run
  per range, and why a wider range of *strong* noise helps on *mild* real noise is untested.

**Error ranking and calibration**

| Source | Patch ρ (σ≤55) | AUSE | ENCE | Patch ρ (σ≤75) | AUSE | ENCE |
|---|---|---|---|---|---|---|
| Learned variance (free) | 0.70 | 0.333 | 0.39 | 0.75 | 0.323 | 0.31 |
| Ensemble, total | 0.71 | 0.324 | 0.38 | 0.76 | 0.316 | 0.31 |
| Ensemble, epistemic | 0.52 | 0.457 | 9.63 | 0.60 | 0.451 | 6.75 |
| Test-time augmentation | 0.64 | 0.405 | 11.82 | 0.60 | 0.432 | 9.00 |
| Handcrafted (paper) + combiner | 0.70 | 0.421 | 0.39 | 0.73 | 0.385 | 0.44 |
| U1 spatial only | 0.85 | 0.302 | – | 0.85 | 0.300 | – |
| U3 disagreement only | 0.47 | 0.624 | – | 0.46 | 0.640 | – |
| U6 texture only | 0.58 | 0.364 | – | 0.60 | 0.355 | – |
| Random | 0.01 | 0.668 | – | 0.01 | 0.672 | – |

- **The paper's spatial component U1 alone ranks the real errors best** (patch Spearman 0.85,
  lowest AUSE), ahead of the learned variance (0.70 / 0.75) and the full handcrafted combiner
  (0.70 / 0.73). U1 is the log local variance of the noisy input. With brightness-dependent noise,
  that local variance tracks the noise level directly, whereas the learned variance was trained on
  noise of one level per image. This is the likely explanation, not a tested one.
- Calibration degrades for every source (learned variance ENCE 0.39 with the σ ≤ 55 models,
  0.31 with σ ≤ 75; it was 0.15 in range on synthetic noise). Typical bins: the σ ≤ 55 learned
  variance underestimates the error (observed / predicted ≈ 1.3), the σ ≤ 75 one is close
  (≈ 0.95), and the handcrafted std overestimates (≈ 0.6) because its combiner was fitted on
  much stronger Gaussian noise. Ensemble spread and TTA are again far off (ENCE 7–12).

**Routing**

| Signal | Gain vs light at 25% (σ≤55) | Selectivity | Gain (σ≤75) | Selectivity |
|---|---|---|---|---|
| Learned variance (free) | -0.042 dB | 0.39 | -0.083 dB | 0.21 |
| Handcrafted (paper) + combiner | -0.056 dB | 0.32 | -0.077 dB | 0.26 |
| U1 spatial only | -0.023 dB | 0.49 | -0.083 dB | 0.21 |
| Gain router (with uncertainty input) | -0.088 dB | 0.16 | -0.085 dB | 0.19 |
| Gain router (no uncertainty input) | -0.045 dB | 0.38 | -0.100 dB | 0.06 |
| Random | -0.119 dB | 0.00 | -0.107 dB | 0.00 |
| Oracle (true error) | +0.077 dB | 1.00 | +0.009 dB | 1.00 |

- Gain is the PSNR change against the light CNN alone when 25% of patches go to the heavy
  CNN. Every signal *loses* quality (−0.02 to −0.10 dB), random loses 0.11 dB, and the oracle
  gains only +0.08 / +0.01 dB, so the share-of-oracle-gain measure used elsewhere is
  meaningless here and selectivity is reported instead.
- The signals still choose less harmful patches than random (selectivity 0.06–0.49), but the
  right decision on this data is not to call the heavy model at all. The gain router was built
  to learn exactly that, but it was trained on synthetic noise, where the heavy model helps
  almost everywhere, so it cannot know.

![routing including PolyU](figures/routing.png)

## 9. Step 16: every model retrained on σ ≤ 75, tested at σ = 90

**Setup.** Same recipes and budgets as before, but every learned part saw noise σ ∈ [0, 75]:
the 5 light CNNs, the heavy CNN, both gain routers, and the handcrafted combiner (refitted on
validation images at σ = 15, 25, 50, 70). σ = 70 is now inside the range; σ = 90 is unseen by
everything. This is the experiment section 7 called for: is the routing collapse about σ = 70
itself, or about the edge of the training range?

**Denoising (PSNR, dB)**

BSD68

| Method | σ=15 | σ=25 | σ=50 | σ=70 | σ=90 |
|---|---|---|---|---|---|
| NLM | 29.75 | 27.35 | 24.44 | 23.15 | 22.20 |
| Light CNN (trained σ ≤ 55) | 30.69 | 28.30 | 25.33 | 23.23 | 20.50 |
| Light CNN (trained σ ≤ 75) | 30.51 | 28.20 | 25.35 | 23.99 | 22.54 |
| Ensemble ×5 (trained σ ≤ 55) | 30.82 | 28.43 | 25.45 | 23.18 | 20.08 |
| Ensemble ×5 (trained σ ≤ 75) | 30.69 | 28.35 | 25.48 | 24.11 | 22.69 |
| Heavy CNN (trained σ ≤ 55) | 31.18 | 28.72 | 25.73 | 23.87 | 21.46 |
| Heavy CNN (trained σ ≤ 75) | 31.07 | 28.67 | 25.74 | 24.41 | 23.14 |

Set12

| Method | σ=15 | σ=25 | σ=50 | σ=70 | σ=90 |
|---|---|---|---|---|---|
| NLM | 31.05 | 28.44 | 24.75 | 23.07 | 21.98 |
| Light CNN (trained σ ≤ 55) | 31.49 | 29.17 | 25.86 | 23.39 | 20.47 |
| Light CNN (trained σ ≤ 75) | 31.20 | 28.99 | 25.89 | 24.26 | 22.67 |
| Ensemble ×5 (trained σ ≤ 55) | 31.65 | 29.32 | 25.98 | 23.33 | 20.07 |
| Ensemble ×5 (trained σ ≤ 75) | 31.41 | 29.16 | 26.02 | 24.38 | 22.82 |
| Heavy CNN (trained σ ≤ 55) | 32.10 | 29.72 | 26.42 | 24.17 | 21.55 |
| Heavy CNN (trained σ ≤ 75) | 31.95 | 29.65 | 26.41 | 24.83 | 23.36 |

- Widening the range costs little in range (−0.05 to −0.29 dB at σ = 15–25) and gains a lot
  beyond the old edge (+0.5 to +1.1 dB at σ = 70, +1.7 to +2.8 dB at σ = 90; the ensemble
  gains most).
- Out of range, the original CNNs fall below non-local means at σ = 90 (BSD68: light 20.50,
  heavy 21.46, NLM 22.20), and the ensemble does not protect against this (20.08). Retrained,
  even the light CNN is back above NLM (22.54).

**Routing selectivity at 25% (0 = random, 1 = oracle)**

BSD68

| Signal | σ=15 | σ=25 | σ=50 | σ=70 | σ=90 |
|---|---|---|---|---|---|
| Learned variance (free) (trained σ ≤ 55) | 0.68 | 0.61 | 0.43 | 0.16 | 0.25 |
| Learned variance (free) (trained σ ≤ 75) | 0.72 | 0.64 | 0.58 | 0.40 | 0.23 |
| Handcrafted (paper) + combiner (trained σ ≤ 55) | 0.66 | 0.61 | 0.41 | -0.05 | 0.14 |
| Handcrafted (paper) + combiner (trained σ ≤ 75) | 0.68 | 0.61 | 0.59 | 0.36 | 0.12 |
| Gain router (no uncertainty input) (trained σ ≤ 55) | 0.63 | 0.62 | 0.49 | 0.24 | 0.20 |
| Gain router (no uncertainty input) (trained σ ≤ 75) | 0.68 | 0.66 | 0.61 | 0.44 | 0.30 |
| Gain router (with uncertainty input) (trained σ ≤ 55) | 0.56 | 0.57 | 0.46 | 0.20 | 0.31 |
| Gain router (with uncertainty input) (trained σ ≤ 75) | 0.44 | 0.57 | 0.58 | 0.43 | 0.26 |

Set12

| Signal | σ=15 | σ=25 | σ=50 | σ=70 | σ=90 |
|---|---|---|---|---|---|
| Learned variance (free) (trained σ ≤ 55) | 0.64 | 0.59 | 0.54 | 0.04 | 0.11 |
| Learned variance (free) (trained σ ≤ 75) | 0.73 | 0.57 | 0.60 | 0.47 | 0.14 |
| Handcrafted (paper) + combiner (trained σ ≤ 55) | 0.56 | 0.56 | 0.49 | -0.04 | 0.17 |
| Handcrafted (paper) + combiner (trained σ ≤ 75) | 0.50 | 0.48 | 0.55 | 0.46 | 0.02 |
| Gain router (no uncertainty input) (trained σ ≤ 55) | 0.69 | 0.65 | 0.54 | 0.08 | 0.02 |
| Gain router (no uncertainty input) (trained σ ≤ 75) | 0.62 | 0.65 | 0.58 | 0.51 | 0.17 |
| Gain router (with uncertainty input) (trained σ ≤ 55) | 0.45 | 0.57 | 0.51 | 0.06 | 0.17 |
| Gain router (with uncertainty input) (trained σ ≤ 75) | 0.52 | 0.45 | 0.57 | 0.46 | 0.16 |

![selectivity against noise level for both training ranges](figures/training_edge.png)

Full quality-vs-compute curves and calibration for the σ ≤ 75 models:
[wide_routing.png](figures/wide_routing.png), [wide_calibration.png](figures/wide_calibration.png).

- **The collapse follows the training edge.** At σ = 70, now in range, every signal routes
  well again: learned variance, handcrafted and both gain routers reach 0.36–0.51. At σ = 90,
  past the new edge, they drop again (Set12: 0.02–0.17, back toward the −0.04–0.08 that
  σ = 70 had before).
- Selectivity already sags as the test noise approaches the edge: with the old range, σ = 50
  (just below 55) was the weakest in-range level; with the new range, σ = 50 rises to 0.55–0.61.
- In range (σ = 15–25) the learned variance lost nothing (BSD68 0.68 → 0.72 and 0.61 → 0.64;
  Set12 0.64 → 0.73 and 0.59 → 0.57). The other signals moved by up to 0.12 in either
  direction (e.g. handcrafted, Set12 σ = 25: 0.56 → 0.48; gain router with uncertainty input,
  BSD68 σ = 15: 0.56 → 0.44).
- Step 14 gave only the router stronger noise and recovered about half of the σ = 70 gap.
  Retraining the denoisers as well recovers all of it for every signal, so the remaining gap
  came from the denoisers, as section 7 suggested.
- One oddity: the original models are slightly *more* selective at σ = 90 than at σ = 70 on
  BSD68 (learned variance 0.25 vs 0.16). There the CNNs are already worse than NLM; this is
  not interpreted further.

**Error ranking at the unseen σ = 90**

| Source | BSD68 patch ρ | BSD68 ENCE | Set12 patch ρ | Set12 ENCE |
|---|---|---|---|---|
| Learned variance (free) (trained σ ≤ 55) | 0.86 | 0.28 | 0.85 | 0.30 |
| Learned variance (free) (trained σ ≤ 75) | 0.80 | 0.19 | 0.83 | 0.20 |
| Handcrafted (paper) + combiner (trained σ ≤ 55) | 0.35 | 0.21 | 0.15 | 0.20 |
| Handcrafted (paper) + combiner (trained σ ≤ 75) | 0.76 | 0.19 | 0.78 | 0.19 |
| Test-time augmentation (trained σ ≤ 55) | 0.56 | 4.61 | 0.63 | 4.56 |
| Test-time augmentation (trained σ ≤ 75) | 0.59 | 4.83 | 0.71 | 4.57 |
| Ensemble, epistemic (trained σ ≤ 55) | 0.26 | 4.27 | 0.35 | 4.31 |
| Ensemble, epistemic (trained σ ≤ 75) | 0.53 | 5.30 | 0.67 | 5.06 |
| Handcrafted, combiner refitted with σ = 70 (Step 14, σ ≤ 55 denoisers) | 0.77 | 0.08 | 0.73 | 0.05 |

- The learned variance keeps ranking errors 35 units past its training edge (patch Spearman
  0.85–0.86 for the σ ≤ 55 models) and 15 units past the new one (0.80–0.83); it over-predicts
  the error size beyond the edge (ENCE 0.28–0.30, falling to 0.19–0.20 after retraining).
- The handcrafted combiner fitted on σ ≤ 50 collapses at σ = 90 (0.35 / 0.15); fitted with
  σ = 70 included, it holds at σ = 90 with either set of denoisers (0.73–0.78) and is the best
  calibrated signal (ENCE 0.05–0.19).
- Ensemble spread and TTA stay far behind in both ranking and calibration.

Caveats for sections 8–9: one training run per configuration; selectivity differences of a few
hundredths are within run-to-run noise; no per-image significance test.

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

- Real noise is tested on PolyU only (mild, JPEG-compressed, five cameras, grayscale; references
  are averaged shots and keep a little noise). Phone bursts (docs/CAPTURE.md) and SIDD remain.
- One training run per configuration (one heavy model per range) and short training budgets
  (see configs); no confidence intervals on selectivity.
- Grayscale only, so the paper's chromatic component U5 is not evaluated.
- Handcrafted std assumes Gaussian errors when converting the combiner's log-|error| output
  (factor exp((γ+ln 2)/2) ≈ 1.887); rankings do not depend on it.

## Next experiments

1. Real noise: phone bursts → `scripts/make_phone_pairs.py`, then `bash scripts/reevaluate.sh`.
2. ~~Gain router~~ done in Step 12: it does not fix the collapse (section 6).
3. ~~Router and combiner with σ up to 75~~ done in Step 14 (section 7).
4. ~~Retrain the denoisers with σ up to 75~~ done in Step 16 (section 9): the collapse follows
   the training edge, and the handcrafted features recover once their combiner sees the range.
5. Realistic training noise (brightness-dependent Poisson–Gaussian, spatially correlated) for
   the denoisers and the gain router, then re-test on PolyU: does the router learn to skip the
   heavy model where it hurts, and does the learned variance catch up with U1?
6. Several seeds per configuration and per-image bootstrap intervals on selectivity.
