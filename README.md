# Where to spend the light

**Can a denoiser tell where it is wrong, and should it decide where a microscope looks again?**

[![tests](https://github.com/Shalini180/UncertainDenoise/actions/workflows/tests.yml/badge.svg)](https://github.com/Shalini180/UncertainDenoise/actions/workflows/tests.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![paper](https://img.shields.io/badge/extends-IEEE%20Access%202025-00629b.svg)](https://doi.org/10.1109/ACCESS.2025.3640164)

![One real sample: a noisy frame, the denoised image, where not to trust it, and where the next light went; and the light each rule saves on familiar microscopes and an unseen wide-field one](docs/figures/teaser.png)

Every exposure damages a living sample, so a fluorescence microscope should image again only where
it matters. This project trains a denoiser that also predicts **where it is likely to be wrong**,
then tests, on real recordings from confocal, two-photon and wide-field microscopes, whether that
prediction is a good guide for **where to spend the next light**. Usually it is, saving 30–45% of
the light; on an unseen wide-field microscope it is not, and a one-line rule is safe in both
cases.

It extends my IEEE Access paper on uncertainty-guided denoising
([Shalini & Joshua, 2025](https://doi.org/10.1109/ACCESS.2025.3640164)) from handcrafted
uncertainty and classical filters to learned uncertainty, real noise and adaptive acquisition.

## Key findings

Light saved is measured against spreading the same light evenly, for the same image quality, on
real frames (FMD dataset, held-out fields of view). "Held out" means the denoiser never saw that
microscope type in training (leave-one-microscope-out, mean of 3 training runs per held-out microscope).
Intervals and per-run numbers: [docs/ACQUISITION.md](docs/ACQUISITION.md).

| Rule for choosing where to re-image | Familiar microscopes | Confocal held out | Two-photon held out | Wide-field held out | Denoiser beyond its training range |
|---|---:|---:|---:|---:|---:|
| **Expected reduction** = uncertainty ÷ (frames taken + 1), free | **38%** | **43%** | **33%** | **−1%** | **27%** |
| Learned uncertainty alone | 39% | 43% | 34% | −7% | 15% |
| U1 local variance (the paper's handcrafted cue) | 33% | 43% | 33% | −15% | 26% |
| Brightness | 22% | 34% | 5% | −168% | 4% |
| Random | −13% | −14% | −15% | −18% | −17% |
| Greedy oracle (knows the truth) | 41% | 46% | 28% | 4% | 38% |

1. **Uncertainty-guided re-imaging saves about 30–45% of the light** for the same image quality,
   on familiar microscopes (+1.49 dB over even imaging at 4 frames per pixel, interval +0.90 to
   +2.18) and on held-out confocal and two-photon microscopes alike.
2. **The exception is the wide-field microscope, not novelty as such.** Wide-field images have
   about half as much to gain even when the model was trained on them; when the model has never
   seen one, almost nothing can be gained (oracle +0.16 dB), learned uncertainty and U1 lose a
   little, and re-imaging the brightest regions is a disaster (about −3.8 dB): it keeps
   re-imaging the same cells. All three training runs agree.
   ![Leave one microscope out: gain over even imaging per rule, one marker per training run](docs/figures/lomo.png)
3. **A free, count-aware rule is safe everywhere:** dividing the uncertainty by the frames
   already taken keeps nearly all of the saving wherever there is one and ties with even imaging
   where there is none (worst of 3 runs −0.06 dB). A learned gain network does no better.
4. **Outside its training range, the uncertainty breaks before the image does:** on single frames
   the image is only 0.4 dB worse, but the calibration error rises from 0.21 to 3.06, and
   uncertainty-guided re-imaging keeps only a third of its saving.
5. **Part 1 (camera noise and synthetic benchmarks):** routing patches to a bigger network by
   uncertainty works inside the training noise range and fades at its edge, and the edge moves
   when the models are retrained. On real camera noise the bigger network is *worse* than the
   small one. [docs/RESULTS.md](docs/RESULTS.md)

## Try it in the browser

![The app: a confocal sample after several re-imaging rounds, with the light-spent map and the live score](docs/figures/app.png)

[`app/index.html`](app/index.html) runs the trained denoiser in the browser on the GPU (WebGL2
shaders written for this project, no machine-learning library, no server). It ships 25 real
frames per sample, so re-imaging a patch adds that patch's next recorded frame. Choose a sample and
a rule, re-image a quarter of the image at a time, and watch the score against even imaging; or
denoise your own image. On every load it checks itself against the Python model (largest pixel
difference 2.4 × 10⁻⁴).

```bash
python scripts/export_app.py && python -m http.server -d app 8000   # then open localhost:8000
```

## How it works

```mermaid
flowchart LR
  A[Frames acquired so far] --> B[Average + frames-per-pixel map]
  B --> C[Denoising CNN with a variance head]
  C --> D[Denoised image]
  C --> E[Predicted error per pixel]
  E --> F{Rule scores every 32x32 patch}
  F -->|top 25%| G[Re-image: one more real frame]
  G --> A
```

- **Denoiser:** a DnCNN-style network (178k parameters) whose second head predicts the variance of
  its own error; the variance head is trained on detached features, so it cannot change the image.
- **Honest evaluation:** each field of view's 50 frames are split once; 25 can be "acquired", the
  other 25 form a reference that is never used as input. PSNR is corrected for the reference's own
  small noise. Microscope types are held out entirely for the unseen condition.
- **Every rule is compared with random and with an oracle in every round**, not only in the first:
  in round one all rules look alike (selectivity 0.91–0.92); the differences appear later.

## What is new, and what is not

Adaptive illumination (CLEM, 2007), uncertainty-driven re-scanning (Ye et al., *Optics Express*
2025) and expected-reduction sampling (SLADS, 2018; expected error reduction, 2001) already exist.
What this project adds is the evidence of **when** uncertainty-guided acquisition helps and when
it hurts (a wide-field microscope the model has not seen, a model beyond its training range),
tested by holding out each microscope type in turn, with random and oracle references and
repeated rounds, and a free rule that is safe in every case tested. Details and references:
[docs/NOVELTY.md](docs/NOVELTY.md).

## Reproduce

Everything runs on a laptop (Apple Silicon or CUDA or CPU); scripts are logged and resumable.

| Step | Command | Time (M-series Mac) |
|---|---|---|
| Setup, data, tests | `bash scripts/setup.sh` | ~10 min |
| Part 1: synthetic and camera noise | `bash scripts/run_all.sh`, then `run_router.sh`, `run_wide.sh`, `run_step16.sh` | ~7 h total |
| Part 2: microscopy data | `bash scripts/get_fmd.sh` | ~5 min |
| Microscopy denoisers | `bash scripts/run_step19.sh` | ~1 h |
| Where to spend the light | `bash scripts/run_step20.sh` | ~30 min |
| Leave one microscope out × 3 seeds | `bash scripts/run_step22.sh` | ~5 h |
| App and front-page figure | `python scripts/export_app.py`, `python scripts/make_teaser.py` | ~2 min |

The full guide, with every option and design decision, is [docs/GUIDE.md](docs/GUIDE.md).

## Engineering

- 48 tests, including end-to-end runs of every study on generated stand-in data; they run on
  every push (CPU-only, no datasets needed).
- Torch-free checkpoint reader and batch-norm folding: the browser model reproduces the
  PyTorch evaluation exactly (38.289 dB both).
- Bootstrap intervals over fields of view, several training seeds, and nothing tuned on test data.

## Repository

```
src/udenoise/   models, training, evaluation, microscopy simulator (fmd.py), re-imaging study
                (fmd_acq.py), summaries, figures, app export
scripts/        one script per step, plus logged, resumable runners (run_*.sh)
configs/        base.yaml (Part 1), fmd.yaml (Part 2), variants
app/            index.html: the in-browser app (app/data/ is generated)
docs/           ACQUISITION.md (Part 2), RESULTS.md (Part 1), NOVELTY.md, GUIDE.md, figures/
tests/          unit and end-to-end tests
```

## Data and credits

FMD fluorescence microscopy (Zhang et al., CVPR 2019), PolyU real camera noise (Xu et al. 2018),
Train400 / Set12 / BSD68 (Zhang et al., IEEE TIP 2017); each keeps its own terms and is downloaded
by the scripts, not stored here. The code is MIT-licensed ([LICENSE](LICENSE));
cite with [CITATION.cff](CITATION.cff).
