# Solv3R on KITTI odometry

Tools to run Solv3R on [KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) sequences on an
8 GB laptop GPU, score the camera trajectories against the ground truth, and build an interactive drive-through
viewer of the reconstructions.

**Live viewer:** `https://janakadilshansendnayake.github.io/kitti-solv3r/` (the `gh-pages` branch of this fork)

Everything here runs from the repository root after `pip install -e .`, with a CUDA build of PyTorch.

## What is added

| File | What it does |
|---|---|
| `kitti_seq.py` | Downloads only the frames you need (one sequence, one camera, every n-th frame) from KITTI's 65 GB colour zip, using HTTP range requests on the zip's index. Sequence 00, left camera, every 2nd frame: 1.8 GB instead of 65 GB. |
| `run_kitti.py` | Streaming Solv3R on a KITTI sequence with KITTI-format poses and scores (ATE, KITTI translation / rotation drift after Sim(3) alignment). Switches Solv3R's bf16 autocast to **fp16 on pre-Ampere GPUs** (RTX 20xx, T4), where bf16 is emulated and its attention falls back to a kernel whose memory grows with the square of the tokens. |
| `offline_windowed.py` | Offline Solv3R over a whole sequence: overlapping windows of 32 views (12 shared), each solved together, chained by the similarity transform that best matches their shared cameras (rotations averaged, then scale and translation from the camera centres). |
| `offline_kitti.py` | Offline Solv3R on one clip, all views solved together (used to compare settings). |
| `package_site.py` | Turns a reconstruction into the viewer's data: chunked point files, an overview cloud, camera images, `meta.json`. Optional sky removal with the repo's sky segmentation. |
| `run_all.ps1` | Runs `offline_windowed.py` and `package_site.py` over several sequences. |
| `reconstruct.py` | Runs `examples/streaming.py` with the fp16 switch (point cloud + the repo's stream viewer). |
| `make_viewer.py`, `viewer/drive_viewer.html` | A single-file drive-through viewer for one result (the hosted site is the multi-sequence version). |
| `ply_to_html.py` | A browser viewer for any `.ply` from the repo's tools. |

## Quick start (sequence 04, 0.11 GB download)

```
python kitti/kitti_seq.py 04 --stride 2 --out data/kitti            # left colour camera, every 2nd frame
# ground truth: https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip (1.3 MB),
# unzipped into data/kitti so that data/kitti/dataset/poses/04.txt exists
python kitti/offline_windowed.py --kitti data/kitti/dataset --seq 04 --out outputs/kitti/seq04
python kitti/package_site.py outputs/kitti/seq04/solve.npz --frames data/kitti/dataset/sequences/04/image_2 --site site --sky-mask
```

## Settings (chosen on a dev clip; see [PROTOCOL.md](PROTOCOL.md))

All settings were chosen on one dev clip, sequence 00 frames 0–299, every 2nd frame (150 views), and then frozen. Same
frames for every row (RTX 2070 Max-Q, fp16):

| Setting | Translation drift | Rotation drift | ATE | Time |
|---|---|---|---|---|
| Streaming S4, on arrival / refined | 8.93 / 8.76 % | 7.13 / 7.41 °/100 m | 4.52 / 4.34 m | 260 ms/frame |
| Streaming L8, on arrival / refined | 5.11 / 5.42 % | 5.48 / 6.12 °/100 m | 3.18 / 3.38 m | 936 ms/frame |
| Offline, 150 views at once (32 calls) | 4.47 % | 4.96 °/100 m | 2.44 m | 108 s |
| Offline windows of 60 / overlap 20 (32 calls) | 3.53 % | 3.79 °/100 m | 1.67 m | 38 s |
| Offline windows of 32 / overlap 12 (32 calls) | 3.18 % | 3.48 °/100 m | 1.00 m | 27 s |
| **Offline windows of 32 / overlap 12, 16 calls (frozen)** | **3.00 %** | **3.44 °/100 m** | **0.96 m** | **19 s** |
| Offline windows of 16 / overlap 6 (32 calls) | 4.85 % | 3.28 °/100 m | 1.83 m | 31 s |

fp16 and fp32 agree to within 0.3 % on these scores. Windows of 24–32 views did best; 48–64 views did worse for reasons
not established, and 150 views is beyond the 64-view maximum of Solv3R's training solves. The clip is short (230 m), so
differences of a few tenths of a percent are near the noise; PROTOCOL.md gives the bootstrap intervals.

## Results on full sequences (preliminary)

*These runs used 32 solver calls, before the settings were frozen; the benchmark on all eleven sequences 00–10 with
the frozen settings replaces this table.* Left colour camera, every 2nd frame, 32-view windows, one Sim(3) alignment
per sequence, no loop closure:

| Sequence | Route | Translation drift | Rotation drift | ATE | Main error source |
|---|---|---|---|---|---|
| 04 | 0.39 km, straight | 1.89 % | 0.26 °/100 m | 1.6 m | – |
| 07 | 0.69 km, loop | 4.45 % | 2.08 °/100 m | 7.3 m | loop does not close (~15–20 m) |
| 03 | 0.56 km, winding | 6.55 % | 0.81 °/100 m | 7.5 m | scale drift |
| 06 | 1.23 km, out and back | 6.64 % | 1.59 °/100 m | 18.0 m | ~7° heading error at each U-turn |
| 00 | 3.72 km, many loops | 11.63 % | 1.54 °/100 m | 62.7 m | scale shrinks ~4×, heading drift |
| 01 | 2.45 km, highway | 14.34 % | 0.78 °/100 m | 55.8 m | scale drift (fast, distant scenery) |

Rotation is consistently good; most of the error is the scale drift of a single camera, which grows with route length
and speed. On sequence 06, more window overlap (16, 20) did not reduce the U-turn error (8.9–9.2 %): it comes from
solving the windows that contain a ~180° turn, not from the joins.

## Data and licences

KITTI images and ground truth: Geiger, Lenz, Urtasun, CVPR 2012, CC BY-NC-SA 3.0. Solv3R weights: non-commercial
use. The scripts in this folder are under the repository's Apache-2.0 licence.
