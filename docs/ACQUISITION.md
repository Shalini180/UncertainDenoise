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

## Protocol (planned)

1. Image every patch once (1 frame; dose 1).
2. Denoise. Each signal scores every patch. Re-image the top 25% with one more frame.
3. Repeat to a dose of about 4, and compare with imaging everything uniformly (2, 3, 4 frames).

**Signals compared:** the denoiser's learned variance; a small network trained to predict the
*gain* (error reduction) of one more frame; the paper's handcrafted U1 (local variance, no
network); brightness (Ye et al.'s baseline); random; and an oracle that knows the true gain.

**Measured:** quality (PSNR, SSIM) against light dose; the dose needed to match uniform
4-frame quality (the light saving); selectivity of each round's choice (0 = random,
1 = oracle); calibration of the final uncertainty map.

**Conditions:** microscopes seen in training (test FOVs); the unseen wide-field microscope; and
noisier inputs than the denoiser was trained on.

## Steps

| Step | What | Status |
|---|---|---|
| 18 | FMD download, cache, frame split, re-imaging simulator, tests | done |
| 19 | Denoiser with learned variance on FMD; input = image + frames-per-pixel map; a second "edge" model never sees single frames | built; `bash scripts/run_step19.sh` |
| 20 | Re-imaging study: signals, gain predictor, shift conditions, figures | planned |
| 21 | Demo app: load an image, see the "don't trust" map and where to re-image | planned |
