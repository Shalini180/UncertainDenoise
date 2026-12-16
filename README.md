# Where to spend the light

**A denoiser that knows where it is wrong decides where a fluorescence microscope should look again.**

[![tests](https://github.com/Shalini180/UncertainDenoise/actions/workflows/tests.yml/badge.svg)](https://github.com/Shalini180/UncertainDenoise/actions/workflows/tests.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![paper](https://img.shields.io/badge/extends-IEEE%20Access%202025-00629b.svg)](https://doi.org/10.1109/ACCESS.2025.3640164)
![runs in the browser](https://img.shields.io/badge/demo-WebGL2%2C%20no%20server-00a884.svg)

![Twelve rounds on real confocal frames: the denoised image, the light map filling in where the network was unsure, and image quality rising faster than with even imaging](docs/figures/demo.gif)

<sub>Real frames, real denoiser, 12 rounds. This 256×256 crop was picked for visible structure, which
favours adaptive imaging; over all test images the saving averages 38%. Make it yourself with
`python scripts/make_demo_gif.py`.</sub>

## In one minute

- **The problem.** Light damages living cells: every exposure bleaches the dye and stresses the
  sample. To get a clean image, microscopists take many noisy frames and average them, and every
  frame costs the sample.
- **The idea.** Denoise after each frame, ask the network *where it is still unsure*, and spend
  the next frame only there.
- **The result.** The same image quality with **33–43% less light** on confocal and two-photon
  microscopes, *including microscope types the network never saw in training*.
- **The catch.** On a wide-field microscope the network has never seen, nothing beats spreading
  the light evenly, and the intuitive rule "re-image the bright parts" loses 3.8 dB.
- **The safe rule.** One line that kept nearly all of the saving where there was one and tied with
  even imaging where there was none, in every test:

```python
score = patch_means(np.exp(log_var), 32) / (frames_taken + 1)   # predicted error, discounted
reimage = top_k(score, n_patches // 4)                            # by how often it was imaged
```

This extends my IEEE Access paper on uncertainty-guided denoising
([Shalini & Joshua, 2025](https://doi.org/10.1109/ACCESS.2025.3640164)) from handcrafted
uncertainty and classical filters to learned uncertainty, real microscope noise, and the
question the paper could not ask: what should the microscope do next?

## Final project: report, video, and how to run it

- **Report** (ICML format): [`docs/report/report.pdf`](docs/report/report.pdf), LaTeX source
  alongside it.
- **Report notebook**: [`UncertainDenoise_report.ipynb`](UncertainDenoise_report.ipynb), with a
  PDF copy in [`UncertainDenoise_report.pdf`](UncertainDenoise_report.pdf).
- **Video presentation** (3 min): [watch on Google Drive](https://drive.google.com/file/d/19Gkh-BqtRorDHwwRI8XT2Q4ne1hlviSf/view?usp=sharing)
- **Code**: this repository. The high-level loop is in [How it works](#how-it-works); the
  steps below run it.

**1. Check the code in a few minutes (no datasets, CPU is fine)**

```bash
git clone https://github.com/Shalini180/UncertainDenoise.git && cd UncertainDenoise
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m pytest -q          # full test suite, including end-to-end runs of every study on stand-in data
```

**2. Run the whole loop on real microscope data (about 2 hours on a laptop GPU)**

Trained weights and the FMD frames are not stored in the repository (data licences), so the
first run downloads the data and trains the denoiser. Apple Silicon (MPS), CUDA, or CPU all work;
CPU is much slower.

```bash
bash scripts/setup.sh        # venv, packages, Part 1 data, tests, smoke test   (~10 min)
bash scripts/get_fmd.sh      # FMD fluorescence microscopy frames               (~5 min, several GB)
bash scripts/run_step19.sh   # train the denoiser with a variance head, evaluate (~1 h)
bash scripts/run_step20.sh   # gain network, then re-imaging study vs random and oracle (~45 min)
```

Results land in `results_fmd/` and `results_acq/` (tables as CSV, figures as PNG). The
leave-one-microscope-out study (`bash scripts/run_step22.sh`, ~5 h) reproduces the main
transfer result. Every step is logged to `logs/` and can be resumed if stopped.

**3. Watch it work: the in-browser demo**

```bash
python scripts/export_app.py                 # writes app/data/: weights, six real scenes, self-check
python -m http.server -d app 8000            # then open http://localhost:8000
```

Pick a sample, pick a rule (start with *Expected reduction*), and press **Re-image next 25%**
a few times, or **Run to 4×**. The page denoises on your GPU, shows where the network is
unsure and where the light went, and scores the result against spreading the same light
evenly. Try a wide-field sample to see the case where adaptive imaging does not pay off.

## Results

Light saved against spreading the same light evenly, for the same image quality, on real frames
from the FMD dataset (fields of view never used in training). "Never seen" means that microscope
type was left out of training entirely; each of those columns is the mean of three training runs.

| Rule for choosing where to re-image | Familiar microscopes | Confocal, never seen | Two-photon, never seen | Wide-field, never seen | Network used beyond its training range |
|---|---:|---:|---:|---:|---:|
| **Expected reduction** = uncertainty ÷ (frames taken + 1) | **38%** | **43%** | **33%** | **−1%** | **27%** |
| Learned uncertainty alone | 39% | 43% | 34% | −7% | 15% |
| U1, the paper's handcrafted cue | 33% | 43% | 33% | −15% | 26% |
| Brightness | 22% | 34% | 5% | −168% | 4% |
| Random | −13% | −14% | −15% | −18% | −17% |
| *Greedy oracle (knows the true image)* | *41%* | *46%* | *28%* | *4%* | *38%* |

![Leave one microscope out: PSNR gain over even imaging for each rule, on familiar (filled) and never-seen (open) microscopes, one marker per training run](docs/figures/lomo.png)

1. **Uncertainty-guided re-imaging works, and it transfers.** On familiar microscopes it gains
   +1.49 dB over even imaging at 4 frames per pixel (95% interval +0.90 to +2.18), and it saves
   as much light on confocal and two-photon microscopes the network never saw. The three
   training runs agree to within a few points.
2. **Wide-field is the exception, and the reason is the microscope, not novelty.** Wide-field
   images have about half as much to gain even when the network was trained on them. When it has
   never seen one, even the oracle saves only 4%, and re-imaging the brightest regions keeps
   hitting the same cells (−3.8 dB). A plausible cause, not tested here: wide-field optics collect
   out-of-focus light, so the error is spread over the whole field instead of sitting on the
   structures.
3. **Discounting by frames already taken makes the rule safe.** Expected reduction stays within a
   few points of the best rule wherever there is light to save, and ties with even imaging where
   there is none (−0.06 to +0.005 dB across runs). A trained gain network did no better.
4. **Uncertainty breaks before the image does.** A network asked to denoise single frames when it
   was trained on 2–16 loses only 0.4 dB of image quality, but its calibration error rises from
   0.21 to 3.06, and learned uncertainty then keeps less than half of its saving.
5. **You can know before you adapt (Step 27).** Under a simple model of how error falls with more
   frames, the best split of a light budget has a closed form, and so does the light it saves:
   Var(√v) / E[v] when error averages like 1/n, zero exactly when the error is spread evenly.
   Computed from two pilot frames denoised separately (their disagreement measures the error, no
   ground truth needed), that forecast ranks the real saving of 432 test images with Spearman
   0.81. The network's own uncertainty only reaches 0.72. Used as a switch with a single
   allocation pass, it beats twelve rounds of re-imaging on never-seen microscopes and never
   adapts on the 90 never-seen wide-field images:

   | On never-seen microscopes (dB over even imaging) | Confocal | Two-photon | Wide-field | Mean |
   |---|---:|---:|---:|---:|
   | Expected reduction, 12 rounds | 1.37 | 1.00 | −0.02 | 0.78 |
   | One pass after 1 pilot frame, with the forecast switch | 1.65 | 1.06 | 0.00 | **0.90** |
   | One pass after 2 pilot frames (both charged), with the switch | 1.84 | 0.75 | 0.00 | 0.86 |
   | *Greedy oracle, 12 rounds* | *1.54* | *0.82* | *0.16* | *0.84* |

## What I would tell someone building this into a microscope

> [!TIP]
> - **Use expected reduction, not raw uncertainty.** It costs nothing, needs no training, and was
>   never meaningfully worse than even imaging in any test.
> - **Do not steer by brightness.** It helped on confocal, barely helped on two-photon, and was
>   badly harmful on wide-field.
> - **Forecast before you adapt.** Take two pilot frames, denoise each on its own, and plug their
>   disagreement into the closed-form saving. If it says there is nothing to gain, image evenly.
> - **Check calibration once per new setup.** In both failure cases here the uncertainty was badly
>   calibrated (calibration error 0.47 or more on the unseen wide-field microscope in every run, and
>   3.06 beyond the training range, against 0.12–0.40 everywhere else). A few fields of view imaged many times are enough to
>   measure it, and that is a cheap warning before trusting the network to steer the light.

## How the conclusion changed

The first test of an unseen microscope used the wide-field one, and adaptive re-imaging lost. The
obvious headline was "it backfires on a new microscope". That was one microscope standing in for
all of them, so I held out each microscope type in turn and trained each split three times (eight
more networks). Confocal and two-photon transferred fine; the failure belonged to wide-field
imaging. The headline, the app and the novelty claims were rewritten to match. Every step,
including the claims that did not survive, is in [docs/ACQUISITION.md](docs/ACQUISITION.md) and
the commit history.

## Try it in the browser

![The app: a confocal sample after several re-imaging rounds, with the light map and the live score against even imaging](docs/figures/app.png)

[`app/index.html`](app/index.html) runs the trained network on your GPU with WebGL2 shaders written
for this project: no machine-learning library and no server. It ships 25 real recorded frames
per sample, so re-imaging a patch shows that patch's next real frame, not a simulation. Pick a
sample and a rule, spend the light a quarter of the image at a time, and watch the score against
even imaging, or denoise your own image. On every load it checks itself against the Python model
(largest pixel difference 2.4 × 10⁻⁴).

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

- **Network:** a DnCNN-style CNN (178k parameters) with a second head that predicts the variance
  of its own error. It sees how many frames each pixel has had, and the variance head is trained on
  detached features, so learning to doubt itself cannot change the image.
- **Honest ground truth:** each field of view's 50 frames are split once: 25 can be "acquired", the
  other 25 form a reference that is never an input. PSNR is corrected for the reference's own
  small noise.
- **Fair comparisons:** every rule is compared with random and with an oracle in every round, not
  only the first. In round one all rules look alike (selectivity 0.91–0.92); the differences
  appear later, when the counts matter.

## What is new, and what is not

Adaptive illumination (CLEM, 2007), uncertainty-driven re-scanning (Ye et al., *Optics Express*
2025) and expected-reduction sampling (SLADS, 2018; expected error reduction, 2001) already exist.
What this project adds is a closed-form account of how much light uneven allocation can save
(optimal allocation ∝ v^(1/(1+α)), saving set by the spread of the error map), a label-free forecast
of that saving from two pilot frames that was tested on 432 images, and evidence of **when**
uncertainty-guided acquisition helps and when it does not, tested by holding out each microscope type in turn with random and oracle references
over repeated rounds; the finding that brightness-guided schemes can fail badly; and a free,
count-aware rule that was safe in every case tested. Details and references:
[docs/NOVELTY.md](docs/NOVELTY.md).

## Limitations

- Acquisition is **replayed from recorded frames**, not run on a live microscope: re-imaging a
  patch adds its next recorded frame. That is real noise, but it cannot capture bleaching or
  sample motion caused by the extra light.
- **One dataset** (FMD: 12 sample/microscope combinations, 8-bit frames) and one patch size
  (32×32, a quarter of the image per round).
- The **greedy oracle is a reference, not a ceiling**: on the unseen two-photon microscope the
  uncertainty rules beat it.
- The wide-field explanation (out-of-focus light) is a hypothesis; nothing here tests it.

<details>
<summary><b>Part 1: camera noise and synthetic benchmarks</b></summary>

Before the microscope work, the project tested the paper's original idea with deep networks:
route each patch to a bigger network only where a small one is unsure. Routing by learned
uncertainty works inside the training noise range and fades at its edge, and the edge moves when
the models are retrained. On real camera noise (PolyU) the bigger network is *worse* than the small
one, and the uncertainty is miscalibrated there. Full results: [docs/RESULTS.md](docs/RESULTS.md).

</details>

<details>
<summary><b>Reproduce everything</b> (a laptop is enough: Apple Silicon, CUDA or CPU)</summary>

Scripts are logged and resumable.

| Step | Command | Time (M-series Mac) |
|---|---|---|
| Setup, data, tests | `bash scripts/setup.sh` | ~10 min |
| Part 1: synthetic and camera noise | `bash scripts/run_all.sh`, then `run_router.sh`, `run_wide.sh`, `run_step16.sh` | ~7 h total |
| Microscopy data | `bash scripts/get_fmd.sh` | ~5 min |
| Microscopy denoisers | `bash scripts/run_step19.sh` | ~1 h |
| Where to spend the light | `bash scripts/run_step20.sh` | ~45 min |
| Leave one microscope out × 3 runs | `bash scripts/run_step22.sh` | ~5 h |
| Know before you adapt (forecast, one-pass allocation) | `bash scripts/run_step27.sh` | ~5 min |
| App and README figures | `python scripts/export_app.py`, `make_teaser.py`, `make_demo_gif.py` | ~2 min |

Every option and design decision: [docs/GUIDE.md](docs/GUIDE.md).

</details>

## Engineering

- **54 tests** run on every push, CPU-only, including end-to-end runs of every study on generated
  stand-in data, so CI needs no datasets.
- **The browser model matches PyTorch exactly** (38.289 dB both): a torch-free checkpoint reader,
  batch-norm folding, and a self-test against reference outputs on every page load.
- **Statistics that hold up:** bootstrap intervals over fields of view, three training runs for the
  transfer study, and nothing tuned on test data.

<details>
<summary><b>Repository layout</b></summary>

```
src/udenoise/   models, training, evaluation, microscopy simulator (fmd.py), re-imaging study
                (fmd_acq.py), leave-one-microscope-out (lomo.py), summaries, figures, app export
scripts/        one script per step, plus logged, resumable runners (run_*.sh)
configs/        base.yaml (Part 1), fmd.yaml (Part 2), variants
app/            index.html: the in-browser app (app/data/ is generated)
docs/           ACQUISITION.md (Part 2), RESULTS.md (Part 1), NOVELTY.md, GUIDE.md, figures/
tests/          unit and end-to-end tests
```

</details>

## Cite

```bibtex
@article{shalini2025uncertainty,
  title   = {Learning-Based Uncertainty-Guided Adaptive Image Denoising:
             A Multi-Scale Patch Selection Framework},
  author  = {Shalini, A. and Joshua, C. J.},
  journal = {IEEE Access},
  volume  = {13},
  year    = {2025},
  doi     = {10.1109/ACCESS.2025.3640164}
}
```

For this repository, use [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button).

## Data and credits

FMD fluorescence microscopy (Zhang et al., CVPR 2019), PolyU real camera noise (Xu et al. 2018),
Train400 / Set12 / BSD68 (Zhang et al., IEEE TIP 2017). Each keeps its own terms; the scripts
download them and none are stored here. The code is MIT-licensed ([LICENSE](LICENSE)).
