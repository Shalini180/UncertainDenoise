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
literature review; check before claiming novelty.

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

Step 20 asks what this means for the decision that matters: **where to spend the light.**

## Steps

| Step | What | Status |
|---|---|---|
| 18 | FMD download, cache, frame split, re-imaging simulator, tests | done |
| 19 | Denoiser with learned variance on FMD; input = image + frames-per-pixel map; a second "edge" model never sees single frames | done (results above) |
| 20 | Re-imaging study: 7 signals (incl. a gain network and the free "expected reduction"), 12 rounds, familiar / unseen / beyond-range conditions, bootstrap intervals, figures | built; `bash scripts/run_step20.sh` |
| 21 | Demo app: load an image, see the "don't trust" map and where to re-image | planned |
