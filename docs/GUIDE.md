# Reproduction and design guide

The front page is [../README.md](../README.md). This guide keeps the details: what is compared,
how it is judged, every command, the outputs and the design decisions.

## Background

A personal research project extending *Learning-Based Uncertainty-Guided Adaptive Image Denoising:
A Multi-Scale Patch Selection Framework* (A. Shalini, C. J. Joshua, IEEE Access 13, 2025,
doi:10.1109/ACCESS.2025.3640164).

That paper estimated per-patch uncertainty with **six handcrafted components** and used it to
choose among classical filters. This project asks the question the paper left open:

> **Does a CNN's *learned* uncertainty point at its real mistakes better than handcrafted
> uncertainty, does it still work when the noise changes (stronger, or real phone noise), and is
> it good enough to decide where to spend a bigger network?**

**Results: [docs/RESULTS.md](RESULTS.md).** In short:

- On synthetic noise the free learned variance is the best and best-calibrated uncertainty, and
  it keeps ranking errors well past the training noise range. The paper's handcrafted
  uncertainty matches it in range and breaks outside it unless its combiner sees that range.
- Routing patches to a bigger network by uncertainty works in range (about 70–80% of the
  oracle's gain) but fades at the edge of the training noise range. Retraining everything on a
  wider range moves the failure to the new edge, and even a router trained to predict where
  the heavy model helps behaves the same way.
- On **real camera noise** (PolyU) the bigger network is *worse* than the small one, so routing
  only costs quality. There the paper's simplest component, U1 (local variance), ranks the
  real errors better than any learned signal.

**Part 2: where to spend the light.** The same question on real fluorescence microscopy (FMD),
where the extra resource is re-imaging a region (more light, more damage to the sample) rather
than a bigger network. Results: [docs/ACQUISITION.md](ACQUISITION.md). In short:

- On familiar microscopes, re-imaging the regions the denoiser is unsure about saves about 39%
  of the light for the same image quality, close to an oracle (41%).
- On an unseen microscope, the same strategy costs quality compared with spreading the light
  evenly, and a brightness rule is a disaster (−3.7 dB).
- A free correction, **expected reduction** (uncertainty ÷ (frames already taken + 1)), keeps
  nearly all of the saving where it exists and does no harm where it does not. A learned
  gain network does no better.

**Try it:** `app/index.html` runs the trained microscopy denoiser in the browser (WebGL2, no
server) on real frames, lets you choose who decides where the light goes, and keeps score
against even imaging. Build it with `python scripts/export_app.py`, serve with
`python -m http.server -d app 8000`.

Data: `bash scripts/get_fmd.sh`;
microscopy denoisers and their evaluation: `bash scripts/run_step19.sh` (-> `results_fmd/`);
the re-imaging study: `bash scripts/run_step20.sh` (-> `results_acq/`).

## What is compared

| Uncertainty source | What it is | Extra cost |
|---|---|---|
| Learned variance | a second output head predicting the per-pixel error variance (Kendall & Gal 2017) | free |
| Test-time augmentation | spread of the 8 flip/rotation predictions | 7 light passes |
| Ensemble (epistemic / total) | spread of 5 independently trained light CNNs (Lakshminarayanan et al. 2017) | 4 light passes |
| Handcrafted + combiner | the paper's components U1-U4, U6 (U5 needs colour) + a learned combiner | CPU filters |
| Single components | U1, U3, U6 alone (sign fixed on validation) | CPU filters |
| Gain router (learned) | a tiny CNN that predicts where the heavy model *helps* (its error reduction), with or without the uncertainty map as input | ~15k FLOPs/pixel |
| Random / Oracle | lower / upper reference (oracle = the true error) | none |

All sources predict the error of the **same light CNN** (8 layers × 32 channels, ~0.06M
parameters). The **heavy CNN** is DnCNN-S size (17 × 64, ~0.56M).

## How each source is judged

1. **Ranking:** Spearman correlation with the true |error| (pixels and 32×32 patches), and
   **sparsification / AUSE**: remove the most-uncertain pixels first; a perfect source removes
   the largest errors first (Ilg et al., ECCV 2018).
2. **Calibration** (sources in error units): predicted std vs observed RMSE, ENCE and NLL.
3. **Usefulness:** route the top-*f* uncertain patches to the heavy CNN and plot PSNR against
   GFLOPs per megapixel, **charging each source its own cost**. The oracle curve is the best any
   router could do.
4. **Under shift:** noise σ 15 / 25 / 50 (inside the training range 0-55), σ 70 and 90 (outside),
   and **real** camera noise: PolyU (100 crops, references averaged over many shots), your own
   phone bursts and, optionally, SIDD.

Denoising quality (PSNR / SSIM) is reported for noisy input, Gaussian, bilateral, non-local means,
their consensus, light, light + TTA, ensemble mean and heavy.

## Setup (Mac, Apple Silicon is fine)

```bash
cd ~/Downloads/UncertainDenoise
bash scripts/setup.sh     # venv + packages + data + tests + smoke test; log in logs/setup.log
```

## Run it

```bash
# (setup.sh already ran get_data.sh: Train400, Set12, BSD68 from the DnCNN repository)
# real noise (strongly recommended; see CAPTURE.md):
python scripts/make_phone_pairs.py data/phone_bursts data/phone_pairs
bash scripts/run_all.sh                       # 5 light seeds + heavy + combiner + evaluation (log: logs/run_all.log)
```

`run_all.sh` takes roughly 1h45 on an M-series Mac (5 light models ~10 min each, heavy ~50 min).
Training budgets are shorter than the original DnCNN schedule, so absolute PSNR sits a few tenths
of a dB below published numbers; all comparisons use the same models, so they are unaffected. Individual steps:

```bash
python scripts/train.py --config configs/base.yaml configs/light.yaml --run light_s0 --set train.seed=0
python scripts/train.py --config configs/base.yaml configs/heavy.yaml --run heavy
python scripts/fit_handcrafted.py             # validation images only
python scripts/evaluate.py                    # -> results/ (tables + figures)
bash scripts/run_router.sh                    # Step 12: gain routers (+/- uncertainty input) + re-evaluation
bash scripts/run_wide.sh                      # Step 14 diagnostic: router + combiner see sigma up to 75
bash scripts/run_step16.sh                    # Step 16: PolyU real noise + sigma 90, then everything retrained on sigma <= 75
python scripts/compare_runs.py results:55 results_wide:75   # Step 17: training-edge figure
```

## Outputs (`results/`)

| File | Contents |
|---|---|
| `denoising.csv` | PSNR / SSIM per method, test set and noise condition |
| `uncertainty.csv` | Spearman, AUSE, ENCE, NLL per source and condition |
| `routing.csv`, `routing_summary.csv` | quality-vs-compute curves; PSNR at 25% routed and share of the oracle's gain |
| `sparsification.csv`, `calibration.csv` | curve data behind the figures |
| `timing.csv` | wall-clock per source (the paper's efficiency theme) |
| `figures/` | `routing.png`, `sparsification.png`, `ause_heatmap.png`, `spearman_patch_heatmap.png`, `calibration.png`, `routing_router.png`, per-condition `example_*.png`, `training.png` |

`results_wide/` holds the same files for the models trained on σ ≤ 75. `python scripts/compare_runs.py
results:55 results_wide:75` draws selectivity against noise level for both
(`docs/figures/training_edge.png`).

## Design decisions worth knowing

- **The variance head cannot change the denoised image** (`detach_var: true`, loss `mse+nll`):
  the denoiser is exactly an MSE DnCNN, so uncertainty is compared on equal footing.
  `loss: nll` / `beta_nll` with `detach_var: false` are available as ablations.
- **Nothing is tuned on test data.** The combiner and component signs are fitted on 32 held-out
  Train400 images; models use the final checkpoint of a fixed schedule.
- **Noise is reproducible:** every method sees the identical noisy image (seeded per image and σ).
- **Blind setting:** classical filters estimate σ themselves (Immerkær 1996), as the CNNs do.
- **Grayscale** throughout (standard for DnCNN comparisons), so the chromatic component U5 is
  implemented but not used; phone and SIDD images are converted to grayscale.

## Layout

```
configs/   base.yaml (data, training, evaluation), light.yaml, heavy.yaml, smoke.yaml,
           router_nounc.yaml, router_wide.yaml, wide.yaml (everything on sigma <= 75), fmd.yaml
docs/      RESULTS.md, ACQUISITION.md (Part 2), NOVELTY.md (prior work: what is and is not new),
           CAPTURE.md (phone burst protocol), figures/
scripts/   get_data.sh, get_polyu.sh, train.py, fit_handcrafted.py, evaluate.py, train_router.py,
           make_phone_pairs.py, make_sidd_pairs.py, make_polyu_pairs.py, compare_runs.py,
           get_fmd.sh, prepare_fmd.py, train_fmd.py, evaluate_fmd.py, run_step19.sh,
           train_gain_fmd.py, acquisition_study.py, run_step20.sh, export_app.py, lomo.py,
           run_step22.sh,
           run_all.sh, reevaluate.sh, run_router.sh, run_wide.sh, run_step16.sh, smoke_test.sh
src/udenoise/
  data.py           images, patches, reproducible noise, real pairs
  classical.py      Gaussian / bilateral / NLM / consensus, Immerkær noise estimate
  handcrafted.py    the paper's components + combiner
  models.py         DnCNN with variance head, FLOP counting
  losses.py         mse, mse+nll, nll, beta-nll
  train.py          training loop        infer.py   prediction, TTA, ensemble
  metrics.py        PSNR, SSIM, Spearman, sparsification/AUSE, calibration
  routing.py        uncertainty-guided routing curves
  router.py         gain router: learns where the heavy model helps (Step 12)
  evaluate.py       the full study      figures.py  all figures
  realnoise.py      phone bursts, SIDD and PolyU -> clean/noisy pairs
  fmd.py            FMD microscopy frames, independent references, re-imaging simulator (Part 2)
  fmd_train.py      microscopy denoiser: frame mean + frames-per-pixel map in, learned variance out
  fmd_eval.py       denoising and uncertainty on held-out and never-seen microscopes
  fmd_acq.py        re-imaging rounds, the signals, the gain network (Step 20)
  fmd_summary.py    light saving, gain over uniform imaging, selectivity, bootstrap intervals
  app_export.py     torch-free checkpoint reader, batch-norm folding, numpy check, app assets
  lomo.py           leave-one-microscope-out x seeds: train, evaluate, re-imaging study (Step 22)
app/       index.html: the in-browser app (WebGL2 inference); app/data/ is generated
tests/     unit tests + an end-to-end run with stand-in models (no torch needed)
```

## References

- K. Zhang et al., Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising, IEEE TIP 2017 (DnCNN; Train400 / Set12 / BSD68 via github.com/cszn/DnCNN).
- A. Kendall, Y. Gal, What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?, NeurIPS 2017.
- B. Lakshminarayanan et al., Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles, NeurIPS 2017.
- M. Seitzer et al., On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks, ICLR 2022 (β-NLL).
- E. Ilg et al., Uncertainty Estimates and Multi-Hypotheses Networks for Optical Flow, ECCV 2018 (sparsification, AUSE).
- D. Levi et al., Evaluating and Calibrating Uncertainty Prediction in Regression Tasks, Sensors 2022 (ENCE).
- J. Immerkær, Fast Noise Variance Estimation, CVIU 1996.
- Y. Zhang et al., A Poisson-Gaussian Denoising Dataset with Real Fluorescence Microscopy Images, CVPR 2019 (FMD).
- C. T. Ye et al., Learned, Uncertainty-driven Adaptive Acquisition for Photon-Efficient Scanning Microscopy, arXiv:2310.16102.
- J. Xu, H. Li, Z. Liang, D. Zhang, L. Zhang, Real-world Noisy Image Denoising: A New Benchmark, arXiv:1804.02603, 2018 (PolyU real-noise dataset).
- A. Abdelhamed, S. Lin, M. S. Brown, A High-Quality Denoising Dataset for Smartphone Cameras, CVPR 2018 (SIDD).
- K. Yu et al., Path-Restore, IEEE TPAMI 2021; X. Kong et al., ClassSR, CVPR 2021 (related: learned routing by difficulty).
- A. Shalini, C. J. Joshua, Learning-Based Uncertainty-Guided Adaptive Image Denoising, IEEE Access 13, 2025.
- Prior work on adaptive acquisition, expected error reduction, cascades and uncertainty under shift: see NOVELTY.md.
