# What is new here, and what is not (Step 24)

A targeted literature search (December 2026: adaptive illumination and acquisition in
microscopy, learned dynamic sampling, uncertainty-driven acquisition, active learning, model
cascades, uncertainty under dataset shift, dynamic restoration networks). It is not a full
systematic review: check recent preprints again before claiming novelty anywhere.

## Not new: say so plainly

| Idea used in this project | Prior work |
|---|---|
| Spend light unevenly across a sample to reduce photodamage | CLEM: per-pixel control of exposure time cuts photobleaching and phototoxicity 2-10x without losing image quality (Hoebe et al., *Nat. Biotechnol.* 2007). Learned adaptive multiphoton illumination sets laser power per point from the sample's shape (Pinkard et al., *Nat. Commun.* 2021). |
| Re-image where a denoiser is uncertain | Ye et al., *Optics Express* 33(6), 2025 (arXiv:2310.16102): denoise, predict pixel-wise uncertainty, rescan the most uncertain regions; also simulated from recorded frames, also on FMD. |
| Choose the next measurement by uncertainty / by expected improvement | MRI active acquisition with an uncertainty-producing reconstruction and an evaluator that rates each measurement's gain (Zhang et al., CVPR 2019). |
| "Expected reduction" as the selection criterion | SLADS picks the next pixel by its **expected reduction in distortion**, learned by regression (Godaliyadda et al., *IEEE TCI* 2018). In active learning, **expected error reduction** (Roy & McCallum, ICML 2001) is the classic alternative to uncertainty sampling. Our gain network is the SLADS idea; our formula is not a new concept. |
| Confidence-based routing to a bigger model fails in some settings | Jitkrittum et al., NeurIPS 2023: confidence-based cascade deferral can be sub-optimal; post-hoc deferral helps for specialist models, label noise and distribution shift. |
| Uncertainty becomes unreliable under shift | Ovadia et al., NeurIPS 2019: calibration degrades under dataset shift and post-hoc calibration falls short. |
| Route image patches by difficulty | Path-Restore (Yu et al., TPAMI 2021), ClassSR (Kong et al., CVPR 2021). |

## What appears new (to the extent of this search)

1. **A head-to-head test of re-imaging rules against random and an oracle, round by round,
   on real repeated-frame microscopy, including a microscope the model never saw.** As far as
   our reading of Ye et al. goes, their main comparison is uncertainty against intensity
   thresholding, without random or oracle references, a learned-gain alternative, or a
   noise-level shift. Here those comparisons are the point (Step 20, and Step 22 for every
   microscope type).
2. **When uncertainty-guided re-imaging fails, and when it does not.** Holding out each
   microscope type in turn, three training runs each (Step 22): on held-out confocal and
   two-photon microscopes it saves as much light as on familiar ones; on an unseen wide-field
   microscope there is almost nothing to gain, uncertainty-guided re-imaging loses slightly to
   even imaging, and brightness-guided re-imaging loses badly (about −3.8 dB). Brightness is
   harmful on wide-field images even when the model was trained on them. This is a cautionary
   result for intensity-based (CLEM-like) schemes in particular, and it locates the failure in
   the microscope's image formation rather than in novelty as such.
3. **A free, count-aware rule that does no harm:** predicted variance ÷ (frames already taken
   + 1). The concept is expected error reduction (above); what is new is the closed form
   derived from a denoiser's learned variance for repeated-measurement averaging, needing no
   training, and the evidence that it keeps nearly all of the saving where adaptive imaging pays
   and avoids the loss where it does not.
4. **Judging a rule on one round hides the differences:** every rule, brightness included,
   reaches selectivity 0.91–0.92 in round one on familiar microscopes; the differences appear
   in later rounds. Evaluations of adaptive acquisition should run several rounds.
5. **Part 1, routing to a bigger denoiser:** routing by uncertainty collapses at the edge of
   the training noise range and the collapse moves with that edge when everything is retrained;
   a learned post-hoc router (the deferral fix suggested by Jitkrittum et al. for shift) does not
   remove it here; on real camera noise (PolyU) the bigger network is worse than the small one.
   These are empirical results for denoising, consistent with the cascade and shift literature,
   not new principles.

Not research contributions: the browser app (engineering) and the noise-corrected PSNR with an
independent reference (good practice; the correction itself is standard statistics).

## Claims to avoid

- "First to use uncertainty for adaptive acquisition" (Zhang et al. 2019; Ye et al. 2025).
- "First to use expected reduction" (SLADS 2018; expected error reduction 2001).
- "Uncertainty fails under shift" or "confidence-based routing fails" as discoveries (Ovadia
  et al. 2019; Jitkrittum et al. 2023). State them as confirmations in a new setting.
- Anything about live samples or hardware: everything here is simulated from recorded frames,
  as in Ye et al.

## Suggested one-sentence positioning

> Uncertainty-guided re-imaging saves 30–45% of the light on confocal and two-photon
> microscopes, even ones the denoiser has never seen, but not on an unseen wide-field microscope;
> a free, count-aware expected-reduction rule keeps the saving where it exists and ties with
> even imaging where it does not.

## References

- R. A. Hoebe et al., Controlled light-exposure microscopy reduces photobleaching and phototoxicity in fluorescence live-cell imaging, *Nature Biotechnology* 25, 249–253 (2007). doi:10.1038/nbt1278
- H. Pinkard et al., Learned adaptive multiphoton illumination microscopy for large-scale immune response imaging, *Nature Communications* 12, 1916 (2021). doi:10.1038/s41467-021-22246-5
- C. T. Ye et al., Learned, uncertainty-driven adaptive acquisition for photon-efficient scanning microscopy, *Optics Express* 33(6), 12269–12287 (2025). doi:10.1364/OE.542640
- Z. Zhang et al., Reducing uncertainty in undersampled MRI reconstruction with active acquisition, CVPR 2019. arXiv:1902.03051
- G. M. D. P. Godaliyadda et al., A framework for dynamic image sampling based on supervised learning, *IEEE Trans. Computational Imaging* 4(1) (2018). arXiv:1703.04653
- N. Roy, A. McCallum, Toward optimal active learning through sampling estimation of error reduction, ICML 2001.
- W. Jitkrittum et al., When does confidence-based cascade deferral suffice?, NeurIPS 2023. arXiv:2307.02764
- Y. Ovadia et al., Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift, NeurIPS 2019. arXiv:1906.02530
- K. Yu et al., Path-Restore: learning network path selection for image restoration, IEEE TPAMI 2021. arXiv:1904.10343
- X. Kong et al., ClassSR: a general framework to accelerate super-resolution networks by data characteristic, CVPR 2021.
- Y. Zhang et al., A Poisson-Gaussian denoising dataset with real fluorescence microscopy images, CVPR 2019 (FMD).
