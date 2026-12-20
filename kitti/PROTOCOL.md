# Benchmark protocol (frozen 2026-12-16, before any test-sequence run)

**Live site:** https://janakadilshansendnayake.github.io/kitti-solv3r/ (3D viewer and [benchmark results](https://janakadilshansendnayake.github.io/kitti-solv3r/results.html))

Every setting below was chosen on the **dev clip only**: KITTI odometry sequence 00, frames 0–299, every 2nd frame
(150 views). Sequence 00 is still reported in full, with a footnote, because its first 300 frames are the dev clip.

## Inputs (all runs)

| | |
|---|---|
| Camera | left colour, `image_2` |
| Frames | every 2nd frame, starting at frame 0 (5 Hz); chosen by frame number, so a folder downloaded with `download.py --stride 2` gives the same frames |
| Resolution | Solv3R's default: long side 504 px (154 × 504 for KITTI) |
| Precision | fp16 (RTX 2070 Max-Q, compute 7.5; fp16 vs fp32 within 0.3 % on the dev clip) |
| Weights | released Solv3R weights (`jgkwak/solv3r`), no fine-tuning |

## Offline (main results): `offline.py`

| Setting | Value | How it was chosen (dev clip) |
|---|---|---|
| Window | 32 views | sweep of 16 / 24 / 32 / 40 / 48 / 60 / 64 / 150 views (with 32 calls): 24–32 best; 32 kept (fewer joins than 24) |
| Overlap | 12 views | as above |
| Solver calls | 16 | head 16 vs head 32 (paired bootstrap): 16 better on ATE (−0.05 m), t_rel (−0.18 pp) and r_rel (−0.05), all with 95 % intervals excluding 0; also the paper's default |
| Cameras | camera head (`pose_enc`) | vs cameras fitted to the rays (the repo's `eval/offline.py`): head 16 has lower ATE (−0.19 m, significant), rays 16 lower t_rel (−0.36 pp, interval includes 0). No clear winner; the head is kept because streaming also uses it (the offline vs streaming comparison then changes one thing), it is faster (19 s vs 26 s) and better on ATE |
| Joins | Sim(3) from the shared cameras: rotations averaged, then scale and translation from the camera centres; each frame keeps the window it is most central in | not tuned |

## Streaming (comparison): `streaming.py`

| Setting | Value | How it was chosen |
|---|---|---|
| Config | L8 | L8 vs S4: L8 lower t_rel by ~3.5 pp on arrival and refined poses (significant) |
| Poses reported | both: on arrival (real-time) and refined (after leaving the recent window) | — |
| Memory stride | `auto` (16 for long sequences) | repo default |
| Frames | `--stride 2` (same frames as offline) | — |

## Scoring (ground truth used only here)

- **Alignment:** one Sim(3) per sequence (Umeyama on camera centres) to the KITTI ground truth of the solved frames.
  The metre scale in all results comes from this alignment; a monocular camera cannot recover it.
- **ATE:** RMSE of camera centres after alignment (m).
- **t_rel, r_rel:** KITTI devkit protocol: all sub-sequences of 100, 200, …, 800 m starting every 10 frames; mean
  translation error (%) and rotation error (° per 100 m).
- Ground-truth poses are for camera 0 (left greyscale); `image_2` is parallel to it, ~6 cm to the side.
- Ground truth is never used inside the pipeline (no GT for joins, window choice or scale).

## Dev-clip results (for reference; `outputs/bench/dev`, `kitti/benchmark/dev_noise.py`)

| Run | ATE (m) | t_rel (%) | r_rel (°/100 m) | Time |
|---|---|---|---|---|
| Offline, head, 16 calls (**frozen**) | 0.955 | 3.00 | 3.44 | 19 s |
| Offline, head, 32 calls | 1.003 | 3.18 | 3.48 | 27 s |
| Offline, rays, 16 calls | 1.195 | 2.64 | 3.36 | 26 s |
| Offline, rays, 32 calls | 1.090 | 2.67 | 3.49 | 44 s |
| Streaming L8, refined | 3.380 | 5.42 | 6.12 | 936 ms/frame |
| Streaming L8, on arrival | 3.178 | 5.11 | 5.48 | 936 ms/frame |
| Streaming S4, refined | 4.343 | 8.76 | 7.41 | 260 ms/frame |
| Streaming S4, on arrival | 4.524 | 8.93 | 7.13 | 260 ms/frame |

Noise: paired bootstrap (4,000 draws) over 10-frame blocks for ATE and over the 18 KITTI sub-segments for t_rel / r_rel;
a difference is called real only if its 95 % interval excludes 0. The clip is short (230 m, 18 sub-segments), so
differences under ~0.3 pp t_rel or ~0.1 m ATE are near the limit of what it can resolve.
