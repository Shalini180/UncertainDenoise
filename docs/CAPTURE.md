# Capturing real-noise pairs with your phone (about 1-2 hours)

Goal: 15-20 scenes. For each scene, a burst of 10-30 frames of the exact same view. Frame 0
becomes the noisy input; the average of the other frames becomes the clean reference
(`scripts/make_phone_pairs.py` aligns them first).

## Rules
1. **Nothing moves.** Rest the phone on a table, books or a tripod, and use the volume button or
   a timer so your finger doesn't shake it. Pick static scenes: no people, pets, screens or plants
   in wind.
2. **Make it noisy:** dim indoor light (one lamp, evening) forces a high ISO. Turn **Night mode
   off**, Live Photo off, flash off, and don't zoom (use the main 1x lens).
3. **Shoot a burst:** on iPhone, swipe the shutter left (or hold it, depending on the iOS
   version) for about 2 seconds. On Android, hold the shutter in burst mode. Aim for 10-30 frames.
4. **Variety:** textures (fabric, books, wood grain), flat walls, fine text, edges, dark corners.
   Avoid blown-out lights.
5. **Privacy:** no faces, documents or screens in frame.

## Into the project
```
data/phone_bursts/
  scene01_bookshelf/   IMG_0001.HEIC ... IMG_0020.HEIC
  scene02_sofa/        ...
```
AirDrop each burst into its own folder (one folder = one scene), then run:
```bash
python scripts/make_phone_pairs.py data/phone_bursts data/phone_pairs
```
It prints the estimated noise level per scene and skips scenes where the phone moved more than
4 pixels. `capture_log.json` records the details for the report.

## What to say about it in the write-up
Phone images are processed by the camera pipeline (demosaicing, the phone's own denoising,
compression), so this noise is spatially correlated and signal-dependent, unlike the Gaussian
noise used for training. That is exactly why it is a useful test of whether uncertainty
estimates survive a real distribution shift. The averaged reference still contains a little
residual noise (about 1/sqrt(N-1) of the input's), so PSNR against it slightly understates
quality; the same reference is used for every method, so comparisons stay fair.
