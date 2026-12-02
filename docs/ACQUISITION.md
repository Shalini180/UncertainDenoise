# Part 2: where to spend the light

**Question.** A fluorescence microscope can image a region longer to get a cleaner picture, but
light damages living samples and fades the dye. A denoiser can clean a short exposure, but it may
invent structure. If the microscope may re-image only a quarter of the sample, **which quarter?**

Part 1 of this project found that "where the denoiser is unsure" and "where extra resources help"
are different questions (sections 6 and 9 of [RESULTS.md](RESULTS.md)), and that uncertainty-based
choices fade outside the training range. Part 2 tests whether the same holds when the extra
resource is light instead of a bigger network.

## What already exists

Ye et al. (*Learned, uncertainty-driven adaptive acquisition for photon-efficient scanning
microscopy*, arXiv:2310.16102) already re-image the most uncertain pixels, and report large light
savings. Their rescans are simulated from recorded frames, as here. As far as a quick reading of
the paper shows, they compare uncertainty-guided re-imaging against intensity-guided re-imaging,
but not against random or oracle choices, not against a predictor of the *gain* from re-imaging,
and not under a shift in noise level. Those comparisons are what Part 2 adds. This is not a full
literature review; check before claiming novelty. A wider search is in
[NOVELTY.md](NOVELTY.md).

## Data

FMD (Zhang et al., *A Poisson-Gaussian Denoising Dataset with Real Fluorescence Microscopy
Images*, CVPR 2019): confocal, two-photon and wide-field microscopes; cells, zebrafish and mouse
brain; 20 fields of view (FOVs) per configuration, 50 raw frames per FOV. `bash
scripts/get_fmd.sh` fetches it with the authors' download script and caches it.

- **Independent reference.** Each FOV's 50 frames are split once: 25 may be "acquired", the other
  25 are averaged into the reference and never acquired (`fmd.split_frames`). Using the dataset's
  50-frame average instead would put the acquired frames' own noise into the reference and
  flatter every extra frame.
- **Re-imaging = more frames.** A patch imaged with *n* frames is the mean of its first *n* pool
  frames (`fmd.Acquisition`). Light dose is counted in full-frame exposures.
- **Splits.** FOVs 19 and 20 of every configuration are the test set, FOV 18 is validation, the
  rest train (`configs/fmd.yaml`). Confocal and two-photon train the models; wide-field is never
  seen, so all of its FOVs are test images for the "unseen microscope" condition.
- **Noise-corrected PSNR.** The reference (25 averaged frames) still has a little noise. Its
  per-pixel variance is estimated from its own frames and subtracted from the measured MSE,
  which is unbiased because those frames are never acquired (`fmd.FOV.corrected_mse`).

## Protocol

1. Image every patch once (1 frame; dose 1).
2. Denoise. Each signal scores every patch. Re-image the top 25% with one more frame.
3. Repeat to a dose of about 4, and compare with imaging everything uniformly (2, 3, 4 frames).

**Signals compared:** the denoiser's learned variance; **expected reduction**, the learned
variance divided by (frames + 1), which is what one more frame removes if the remaining error
shrinks like 1/frames (free, and it accounts for light already spent); a small network trained
to predict the *gain* (error reduction) of one more frame; the paper's handcrafted U1 (local
variance, no network); brightness (Ye et al.'s baseline); random; and an oracle that knows the
true gain.

**Measured:** quality (PSNR, SSIM) against light dose; the dose needed to match uniform
4-frame quality (the light saving); selectivity of each round's choice (0 = random,
1 = oracle); calibration of the final uncertainty map.

**Conditions:** microscopes seen in training (test FOVs); the unseen wide-field microscope; and
noisier inputs than the denoiser was trained on.

## Step 19 results: the microscopy denoisers

Both CNNs (178,610 parameters, about 20 minutes each on the Mac) were trained on confocal and
two-photon images. PSNR is noise-corrected (dB). Every image is imaged uniformly here: all
patches get the same number of frames.

**Held-out fields of view, microscopes seen in training (18 images)**

| Method | 1 frame | 2 frames | 4 frames | 8 frames | 16 frames |
|---|---|---|---|---|---|
| Frame average (no denoising) | 28.05 | 30.82 | 33.66 | 36.58 | 39.79 |
| Non-local means | 31.45 | 33.70 | 36.07 | 38.58 | 41.57 |
| CNN, trained on 1–16 frames | 35.54 | 37.04 | 38.82 | 40.93 | 43.49 |
| CNN, trained on 2–16 frames | 35.16 | 36.99 | 38.77 | 40.89 | 43.47 |

**Wide-field microscope, never seen in training (60 images)**

| Method | 1 frame | 2 frames | 4 frames | 8 frames | 16 frames |
|---|---|---|---|---|---|
| Frame average (no denoising) | 25.31 | 28.24 | 31.15 | 34.09 | 37.26 |
| Non-local means | 25.67 | 28.61 | 31.54 | 34.55 | 37.90 |
| CNN, trained on 1–16 frames | 28.08 | 30.59 | 33.20 | 36.08 | 39.61 |
| CNN, trained on 2–16 frames | 29.05 | 30.68 | 33.35 | 36.33 | 39.77 |

- **Denoising is worth a lot of light on familiar microscopes.** One denoised frame (35.5 dB)
  beats averaging 4 frames without denoising (33.7 dB) and approaches 8 (36.6 dB). The CNN is
  4 dB ahead of non-local means at one frame.
- **On the unseen wide-field microscope the advantage shrinks** to about 2.8 dB at one frame,
  and non-local means barely helps at all.
- The "edge" CNN, which never saw single-frame images, loses only 0.4 dB on them. (On the
  unseen microscope it is even 1 dB better than the main CNN at one frame. With one training run
  per model, this is not interpreted.)

**Does the uncertainty find the real errors?** Patch-level Spearman correlation with the true
error (1 = perfect ranking); ENCE in brackets (calibration, lower is better).

Seen microscopes

| Signal | 1 fr. | 2 fr. | 4 fr. | 8 fr. | 16 fr. |
|---|---|---|---|---|---|
| Learned variance, main CNN | 0.95 (0.21) | 0.94 (0.21) | 0.94 (0.17) | 0.91 (0.21) | 0.91 (0.26) |
| U1 (paper), main CNN's errors | 0.93 | 0.94 | 0.94 | 0.94 | 0.94 |
| Learned variance, edge CNN | 0.88 (3.06) | 0.94 (0.17) | 0.95 (0.15) | 0.95 (0.12) | 0.95 (0.24) |
| U1 (paper), edge CNN's errors | 0.92 | 0.94 | 0.94 | 0.94 | 0.94 |

Unseen wide-field microscope

| Signal | 1 fr. | 2 fr. | 4 fr. | 8 fr. | 16 fr. |
|---|---|---|---|---|---|
| Learned variance, main CNN | 0.63 (0.90) | 0.70 (0.83) | 0.75 (0.71) | 0.76 (0.55) | 0.79 (0.47) |
| U1 (paper), main CNN's errors | 0.74 | 0.75 | 0.75 | 0.77 | 0.78 |
| Learned variance, edge CNN | 0.74 (2.03) | 0.76 (0.86) | 0.75 (0.81) | 0.47 (0.56) | 0.64 (0.55) |
| U1 (paper), edge CNN's errors | 0.84 | 0.78 | 0.77 | 0.78 | 0.78 |

- **On familiar microscopes both signals rank errors almost perfectly** (0.91–0.95). Microscopy
  noise grows with brightness, so where the image is bright the error is large, and even the
  simple U1 sees that.
- **Beyond its training range, the uncertainty breaks before the image does.** On single-frame
  images the edge CNN's denoising drops only 0.4 dB, but its uncertainty becomes badly
  miscalibrated (ENCE 3.06 against 0.21 for the main CNN; NLL +5.2 against −3.1) and ranks
  errors less well (0.88). One frame further in, at 2 frames, it is fine again. This is Part 1's
  training-edge finding, now on real microscope noise.
- **On the unseen microscope the paper's U1 is the more reliable signal at low light**
  (0.74–0.84 against 0.63–0.74 for the learned variance at 1 frame), and the learned variance is
  miscalibrated (ENCE 0.47–2.03). This matches the PolyU camera result in Part 1.
- Unexplained: the edge CNN's learned variance ranks unseen-microscope errors poorly at 8 frames
  (0.47) but not at 4 or 16. One training run per model; not interpreted.

Step 20 asks what this means for the decision that matters: **where to spend the light** (next section).

## Step 20 results: where to spend the light

Start: every patch imaged with one frame. Each of 12 rounds re-images the 25% of patches a
signal ranks highest with one more real frame, so the light dose goes from 1 to 4 frames per
pixel on average. Every signal is compared with **uniform imaging**: the same total light spread
evenly (4 frames everywhere). "Light saved" is how much less light the adaptive run needs than
uniform imaging for the same final quality (for example, 4 frames instead of 6.5 is 39%). 95%
intervals are bootstrapped over fields of view.

**Familiar microscopes** (18 held-out fields of view, main denoiser)

| Signal | PSNR vs uniform at dose 4 (dB) [95% CI] | Beats uniform | Light saved | Selectivity, round 1 | Selectivity, all rounds [95% CI] |
|---|---|---|---|---|---|
| Learned variance (free) | +1.49 [+0.90, +2.18] | 17/18 | 39% | 0.91 | 0.55 [0.38, 0.74] |
| Expected reduction (free) | +1.45 [+0.81, +2.17] | 17/18 | 38% | 0.91 | 0.53 [0.34, 0.73] |
| Gain network (learned) | +1.35 [+0.73, +2.04] | 17/18 | 36% | 0.91 | 0.46 [0.25, 0.66] |
| U1, handcrafted (paper) | +1.24 [+0.59, +1.94] | 15/18 | 33% | 0.92 | 0.46 [0.26, 0.67] |
| Brightness | +0.77 [+0.02, +1.50] | 10/18 | 22% | 0.91 | 0.36 [0.11, 0.55] |
| Random | -0.36 [-0.52, -0.23] | 2/18 | -13% | 0.04 | 0.00 [-0.02, 0.04] |
| Oracle (true gain) | +1.61 [+0.96, +2.43] | 18/18 | 41% | 1.00 | 1 |

**Unseen wide-field microscope** (60 fields of view, main denoiser)

| Signal | PSNR vs uniform at dose 4 (dB) [95% CI] | Beats uniform | Light saved | Selectivity, round 1 | Selectivity, all rounds [95% CI] |
|---|---|---|---|---|---|
| Learned variance (free) | -0.19 [-0.25, -0.14] | 10/60 | -5% | 0.37 | 0.37 [0.34, 0.39] |
| Expected reduction (free) | -0.01 [-0.02, +0.00] | 16/60 | -0% | 0.37 | 0.50 [0.48, 0.51] |
| Gain network (learned) | -0.04 [-0.05, -0.02] | 16/60 | -1% | 0.34 | 0.48 [0.46, 0.49] |
| U1, handcrafted (paper) | -0.46 [-0.55, -0.38] | 5/60 | -13% | 0.33 | 0.20 [0.17, 0.24] |
| Brightness | -3.71 [-3.79, -3.63] | 0/60 | -171% | 0.14 | -1.10 [-1.13, -1.07] |
| Random | -0.58 [-0.61, -0.56] | 0/60 | -17% | -0.00 | -0.00 [-0.01, 0.00] |
| Oracle (true gain) | +0.16 [+0.15, +0.17] | 60/60 | 4% | 1.00 | 1 |

**Familiar microscopes, denoiser never trained on single frames** (18 fields of view, edge
denoiser; the gain network was trained for the main denoiser only, so it is not used here)

| Signal | PSNR vs uniform at dose 4 (dB) [95% CI] | Beats uniform | Light saved | Selectivity, round 1 | Selectivity, all rounds [95% CI] |
|---|---|---|---|---|---|
| Learned variance (free) | +0.51 [-0.16, +1.15] | 11/18 | 15% | 0.87 | 0.35 [0.07, 0.56] |
| Expected reduction (free) | +0.96 [+0.36, +1.55] | 14/18 | 27% | 0.87 | 0.42 [0.21, 0.62] |
| U1, handcrafted (paper) | +0.92 [+0.25, +1.64] | 13/18 | 26% | 0.90 | 0.37 [0.14, 0.61] |
| Brightness | +0.11 [-0.55, +0.88] | 9/18 | 4% | 0.89 | 0.23 [-0.01, 0.48] |
| Random | -0.44 [-0.62, -0.29] | 0/18 | -17% | 0.04 | 0.00 [-0.02, 0.03] |
| Oracle (true gain) | +1.48 [+0.87, +2.30] | 18/18 | 38% | 1.00 | 1 |

![PSNR against light dose, relative to uniform imaging](figures/acq_curves.png)

**What this shows**

1. **On familiar microscopes, uncertainty-guided re-imaging saves about 39% of the light.**
   Re-imaging by learned variance reaches the quality of 6.5 uniform frames with 4 (+1.49 dB,
   95% interval +0.90 to +2.18), beats uniform imaging on 17 of 18 fields of view, and comes
   close to the oracle (41%). The cells carry the error, and every reasonable signal finds
   them.
2. **On an unseen microscope, adaptive re-imaging mostly costs light.** *(Step 22 below narrows
   this: it holds for the wide-field microscope, not for unseen microscopes in general.)* Even the oracle gains
   only 0.16 dB there, because on these wide-field images the error is spread over the whole
   field and spreading the light evenly is already close to the best policy. The learned
   variance loses 0.19 dB to uniform imaging (interval −0.25 to −0.14), U1 loses 0.46 dB,
   and **brightness loses 3.7 dB**. Brightness does not change when a patch gets more frames,
   so it keeps re-imaging the same bright cells: on the example below, 71% of patches never get
   a second frame while the cells get 13.
3. **"Expected reduction" (learned variance ÷ (frames + 1)) is the safe choice.** It is free,
   it is within 0.05 dB of the best signal on familiar microscopes (38% saved), and it is the
   only free signal that is **not worse than uniform imaging on the unseen microscope**
   (−0.01 dB, interval −0.02 to +0.004). It spreads light like the oracle does there, because
   dividing by the frames already taken builds in the diminishing return of each extra frame.
4. **When the denoiser is beyond its training range, the learned variance loses two-thirds of
   its value** (+0.51 dB, interval −0.16 to +1.15, beating uniform imaging on only 11 of 18).
   Step 19 showed why: on single frames its uncertainty is badly miscalibrated (ENCE 3.06).
   Expected reduction (+0.96 dB) and the paper's U1 (+0.92 dB) keep most of the oracle's
   +1.48 dB.
5. **The learned gain network is no better than the free rule.** In training its validation
   selectivity never passed that of expected reduction (0.80 against 0.83). In the study it is
   slightly behind on familiar microscopes and level on the unseen one. This echoes Part 1, where
   a learned router matched but did not beat uncertainty.
6. **Judging a signal on one round hides all of this.** In the first round every signal,
   brightness included, reaches selectivity 0.91–0.92 on familiar microscopes. The differences
   appear in later rounds, once the light already spent starts to matter.
7. **Uneven light has a cost of its own.** Random re-imaging is 0.36–0.58 dB *worse* than
   uniform imaging, because each extra frame on the same patch helps less than the one before.
   A signal has to overcome that cost before it helps at all.

![selectivity per signal](figures/acq_selectivity.png)

Where each signal spent its light (frames per patch at the end), one field of view each:

![light map, familiar microscope](figures/acq_light_map_seen.png)
![light map, unseen microscope](figures/acq_light_map_unseen.png)

**Practical rule from these results:** re-image by *expected reduction*. It gets nearly all of
the available saving on a familiar microscope, and when the microscope or noise level is new it
falls back to spreading light evenly instead of wasting it. Never re-image by brightness alone.

**Caveats.** Re-imaging is simulated from recorded frames, as in Ye et al.; a real scanner
may have to re-scan whole lines rather than square patches. The unseen condition is a single
microscope type with one kind of sample (wide-field, BPAE cells). There is one training run
per model. True gains use the approximation described in `fmd_acq.py` (every patch re-imaged
once; the denoiser's 21-pixel receptive field is smaller than a 32-pixel patch). Our
brightness rule is a simple stand-in for the intensity baseline in Ye et al., not their exact
procedure.

## Step 22 results: leave one microscope out

Each fold trains the denoiser on two microscope types and holds out the third entirely, and
each fold is trained three times (seeds 0, 1, 2). Light saved against even imaging at 4 frames
per pixel, on 30 fields of view of the held-out microscope; mean over the three runs, with the
lowest and highest run in brackets:

| Rule | Confocal held out | Two-photon held out | Wide-field held out |
|---|---|---|---|
| Expected reduction | 43% (42% to 44%) | 33% (31% to 34%) | −1% (−1% to 0%) |
| Learned uncertainty | 43% (42% to 45%) | 34% (31% to 37%) | −7% (−9% to −6%) |
| U1 (paper) | 43% (42% to 43%) | 33% (30% to 35%) | −15% (−16% to −14%) |
| Brightness | 34% (33% to 35%) | 5% (−3% to 11%) | −168% (−171% to −165%) |
| Random | −14% (−14% to −13%) | −15% (−16% to −14%) | −18% (−18% to −17%) |
| Greedy oracle | 46% (46% to 47%) | 28% (27% to 29%) | 4% (4% to 4%) |

![PSNR gain over even imaging for each rule, familiar (filled) and held-out (open) microscope, one marker per training run](figures/lomo.png)

**This corrects Step 20.** A new microscope is not, by itself, the problem: on held-out confocal
and two-photon microscopes, uncertainty-guided re-imaging saves as much light as on familiar
ones (33–43% with expected reduction). The failure seen in Step 20 belongs to the wide-field
microscope. The three training runs agree to within a few points everywhere, so none of this is
the luck of one run. Broken down by microscope type (PSNR gain over even imaging at 4×, dB,
averaged over fields of view and runs; "n" counts field-of-view × run pairs):

| Images | n | Expected reduction | Learned uncertainty | U1 (paper) | Brightness | Random | Greedy oracle |
|---|---|---|---|---|---|---|---|
| Confocal, trained on it | 60 | +1.51 | +1.45 | +1.23 | +0.72 | −0.25 | +1.50 |
| Confocal, held out | 90 | +1.37 | +1.40 | +1.37 | +0.99 | −0.28 | +1.54 |
| Two-photon, trained on it | 48 | +1.38 | +1.34 | +1.15 | +0.73 | −0.52 | +1.63 |
| Two-photon, held out | 90 | +1.00 | +1.07 | +1.02 | +0.14 | −0.35 | +0.82 |
| Wide-field, trained on it | 36 | +0.51 | +0.74 | +0.71 | −0.83 | −0.33 | +0.70 |
| Wide-field, held out | 90 | −0.02 | −0.28 | −0.54 | −3.82 | −0.63 | +0.16 |

- **Wide-field images have about half as much to gain even when the model was trained on
  them** (oracle +0.70 dB, against about +1.5 dB for confocal and two-photon), and brightness
  loses there in every fold. When the wide-field microscope is also unseen, almost nothing can
  be gained (oracle +0.16 dB, 4% of the light), so every imperfect rule loses. A plausible
  reason, not tested here: a wide-field microscope collects out-of-focus light, so its noise and
  error are spread over the whole field instead of sitting on the bright structures, as they do
  with the optical sectioning of confocal and two-photon microscopes.
- **Expected reduction is never meaningfully below even imaging:** on the held-out wide-field
  microscope it ties (−0.02 dB on average; runs from −0.06 to +0.005 dB, one of three above
  zero), and wherever there is light to save it stays within a few points of the best rule.
  Learned uncertainty is as good on held-out confocal and two-photon microscopes but loses
  0.2–0.3 dB on the held-out wide-field one.
- **Brightness is unreliable:** good on confocal, near zero on two-photon, harmful on
  wide-field (−3.8 dB held out).
- The greedy oracle lands below the uncertainty rules on the held-out two-photon microscope in
  every run (+0.82 against about +1.0 dB): it is a reference, not a ceiling.

Familiar microscopes in the same runs (held-out fields of view of the two training
microscope types; folds that train on wide-field include wide-field test images, which pulls
their average down):

| Rule | Confocal held out | Two-photon held out | Wide-field held out |
|---|---|---|---|
| Expected reduction | 27% (25% to 29%) | 34% (33% to 34%) | 39% (38% to 40%) |
| Learned uncertainty | 28% (26% to 30%) | 34% (34% to 35%) | 39% (38% to 39%) |
| U1 (paper) | 26% (25% to 27%) | 31% (30% to 33%) | 34% (33% to 34%) |
| Brightness | 2% (1% to 2%) | 3% (2% to 5%) | 22% (22% to 22%) |
| Random | −14% (−15% to −14%) | −13% (−13% to −13%) | −14% (−14% to −13%) |
| Greedy oracle | 31% (31% to 32%) | 35% (33% to 37%) | 41% (41% to 42%) |

What this means for Step 23 (calibrating on a new microscope): on held-out confocal and
two-photon microscopes there is nothing to repair, and on the held-out wide-field microscope the
best possible rule saves only 4%, which expected reduction already ties without harm. A
calibration step would have almost nothing to recover, so it is not built.

Reproduce: `bash scripts/run_step22.sh` (about 5 hours on an M-series Mac, resumable), then
`python scripts/lomo.py --summary-only` to rebuild the tables and figure from `results_lomo/`.

## Steps

| Step | What | Status |
|---|---|---|
| 18 | FMD download, cache, frame split, re-imaging simulator, tests | done |
| 19 | Denoiser with learned variance on FMD; input = image + frames-per-pixel map; a second "edge" model never sees single frames | done (results above) |
| 20 | Re-imaging study: 7 signals (incl. a gain network and the free "expected reduction"), 12 rounds, familiar / unseen / beyond-range conditions, bootstrap intervals, figures | done (results above) |
| 21 | In-browser app: the trained denoiser on WebGL2, live re-imaging with real frames, strategy comparison, your own image | done (`app/`, see below) |
| 22 | Leave one microscope out (train on two microscope types, test on the third) x 3 training seeds: does the familiar / unseen pattern hold for every microscope? | done, 3 seeds (results above) |
| 23 | Calibrate on a new microscope | not built: Step 22 shows almost nothing to recover |
| 24 | Literature review: what is and is not new | done ([NOVELTY.md](NOVELTY.md)) |
| 25 | Front page, CI, licence, citation, teaser figure | done |
| 26 | README for a general reader: animated demo, takeaways, limitations, how the conclusion changed | done |

## Step 21: the app

`app/index.html` is a self-contained page: the trained microscopy denoiser runs in the visitor's
browser on the GPU through WebGL2 shaders written for this project (no machine-learning library,
no server), with a plain-JavaScript fallback. It holds 25 real frames for each of six held-out
fields of view (four from familiar microscopes, two from the unseen wide-field one), so
re-imaging a patch really adds that patch's next recorded frame.

- Pick a sample and a rule, then re-image a quarter of the patches at a time, or run to 4 frames
  per pixel. The page shows the image, the denoised image, the "don't trust" map, where the
  light went, and the reference, and keeps score against spreading the same light evenly.
- "Compare every strategy" runs all six rules on the current sample and plots them. Checked with
  the real model in headless Chromium on the confocal nuclei sample: every informed rule beats
  even imaging at 4 frames per pixel (brightness +2.58 dB, learned uncertainty +2.52, U1 +2.49,
  expected reduction +2.37), random does not (−0.14). The greedy oracle (+2.20) lands below
  them: it takes the largest immediate gain each round, which is not the best plan over 12
  rounds, so it is a reference rather than a ceiling. The same holds for the study's oracle.
- "Try your own image" denoises a PNG or JPEG on the device and outlines where expected reduction
  would re-image first (one image has no further frames, so it cannot be re-imaged).
- On start the page checks itself: the browser's output on a fixed input must match the numpy
  model, which in turn reproduces the PyTorch evaluation (38.289 dB against 38.289 dB). In
  headless Chromium the WebGL2 engine matches to 2.4e-4 (largest pixel difference).

Build and run locally (no torch needed for the export):

```bash
python scripts/export_app.py              # app/data/: weights, six scenes, check, study numbers
python -m http.server -d app 8000         # then open http://localhost:8000
```

`app/data/` (weights, PNG scenes, check) is git-ignored because it contains FMD frames. The FMD repository is MIT-licensed for
code; no separate licence for the images was found, so cite the dataset (Zhang et al., CVPR 2019)
wherever the app is shown.
