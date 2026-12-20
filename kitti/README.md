# Solv3R on KITTI odometry

**Live site:** https://janakadilshansendnayake.github.io/kitti-solv3r/ (3D viewer and [benchmark results](https://janakadilshansendnayake.github.io/kitti-solv3r/results.html))

Tools to run Solv3R on [KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) sequences on an
8 GB laptop GPU, score the camera trajectories against the ground truth, and build an interactive drive-through
viewer of the reconstructions.

**Live viewer and benchmark:** `https://janakadilshansendnayake.github.io/kitti-solv3r/` (the `gh-pages` branch of this
fork)

Everything here runs from the repository root after `pip install -e .`, with a CUDA build of PyTorch.

## Layout

```
kitti/
├── download.py        download only the frames needed
├── offline.py         offline Solv3R over a whole sequence (the main method)
├── streaming.py       streaming Solv3R (the baseline)
├── common.py          shared: fp16 switch, KITTI pose files, Sim(3) alignment, KITTI scores, plots
├── PROTOCOL.md        the frozen benchmark protocol
├── site/package.py    builds the hosted viewer's data from a reconstruction
├── benchmark/         analyses and the results page
├── scripts/           PowerShell batch runs
└── extras/            early single-result tools
```

| File | What it does |
|---|---|
| `download.py` | Downloads only the frames you need (one sequence, one camera, every n-th frame) from KITTI's 65 GB colour zip, using HTTP range requests on the zip's index. Sequence 00, left camera, every 2nd frame: 1.8 GB instead of 65 GB. |
| `offline.py` | Offline Solv3R over a whole sequence: overlapping windows of 32 views (12 shared), each solved together, chained by the similarity transform that best matches their shared cameras (rotations averaged, then scale and translation from the camera centres). Writes poses, scores, depth (`solve.npz`) and the window joins (`windows.npz`). |
| `streaming.py` | Streaming Solv3R with KITTI-format poses and scores. `--depth` also saves the depth maps. |
| `common.py` | Switches Solv3R's bf16 autocast to **fp16 on pre-Ampere GPUs** (RTX 20xx, T4), where bf16 is emulated and its attention falls back to a kernel whose memory grows with the square of the tokens. Also KITTI pose files, Sim(3) alignment (Umeyama, and rotation-averaged from cameras) and the scores: ATE and the KITTI devkit's translation / rotation drift over 100–800 m. |
| `site/package.py` | Turns a reconstruction into the viewer's data: chunked point files, an overview cloud, camera images, `meta.json`. Optional sky removal with the repo's sky segmentation. |
| `benchmark/drift.py` | Per-window accuracy, scale drift along the chained map, per-join scale error, height error. |
| `benchmark/segment_scale.py` | Scale drift of offline and streaming measured the same way, on 32-frame segments. |
| `benchmark/depth_lidar.py` | Depth against the Velodyne scans projected into the left colour camera. |
| `benchmark/dev_noise.py` | Paired bootstrap intervals for settings compared on the dev clip. |
| `benchmark/tables.py`, `benchmark/build_results_page.py` | Markdown tables and the site's benchmark page. |
| `benchmark/check_depth_convention.py`, `benchmark/lidar_overlay.py` | Checks: Solv3R's depth is z-depth; the LiDAR projection lines up with the image. |
| `scripts/overnight.ps1` | Downloads missing sequences, runs offline and streaming on them, redoes the analyses and the page. |
| `scripts/ablations.ps1` | The ablations: joins fitted on the middle of the overlap only, and 32 solver calls instead of 16. |
| `scripts/run_all.ps1` | `offline.py` and `site/package.py` over several sequences. |
| `extras/offline_clip.py` | Offline Solv3R on one clip, all views solved together (used to compare settings). |
| `extras/reconstruct.py` | Runs `examples/streaming.py` with the fp16 switch (point cloud + the repo's stream viewer). |
| `extras/make_viewer.py`, `extras/viewer/drive_viewer.html` | A single-file drive-through viewer for one result (the hosted site is the multi-sequence version). |
| `extras/ply_to_html.py` | A browser viewer for any `.ply` from the repo's tools. |

## Quick start (sequence 04, 0.11 GB download)

```
python kitti/download.py 04 --stride 2 --out data/kitti            # left colour camera, every 2nd frame
# ground truth: https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip (1.3 MB),
# unzipped into data/kitti so that data/kitti/dataset/poses/04.txt exists
python kitti/offline.py --kitti data/kitti/dataset --seq 04 --out outputs/kitti/seq04
python kitti/site/package.py outputs/kitti/seq04/solve.npz --frames data/kitti/dataset/sequences/04/image_2 --site site --sky-mask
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

## Results on all eleven sequences (frozen protocol)

Left colour camera, every 2nd frame, 32-view windows, 16 solver calls, one Sim(3) alignment per sequence, no loop
closure. Streaming is Solv3R's L8 setting on the same frames (refined poses). The full benchmark (drift, depth against
LiDAR, comparison with published results, ablations) is on the site's benchmark page.

| Sequence | Translation drift | Rotation drift | ATE | Streaming translation drift |
|---|---|---|---|---|
| 00 | 21.13 % | 1.61 °/100 m | 89.5 m | 44.74 % |
| 01 | 9.80 % | 0.80 °/100 m | 35.1 m | 82.42 % |
| 02 | 9.94 % | 1.82 °/100 m | 80.2 m | 50.98 % |
| 03 | 5.39 % | 0.76 °/100 m | 5.7 m | 8.09 % |
| 04 | 2.27 % | 0.37 °/100 m | 1.9 m | 3.37 % |
| 05 | 9.60 % | 1.67 °/100 m | 38.1 m | 30.43 % |
| 06 | 6.17 % | 1.44 °/100 m | 17.0 m | 13.17 % |
| 07 | 9.52 % | 2.27 °/100 m | 16.8 m | 23.93 % |
| 08 | 7.21 % | 1.82 °/100 m | 39.3 m | 45.55 % |
| 09 | 14.72 % | 2.56 °/100 m | 70.6 m | 47.42 % |
| 10 | 7.23 % | 1.93 °/100 m | 13.6 m | 32.76 % |
| **Mean** | **9.36 %** | **1.55 °/100 m** | **37.1 m** | **34.81 %** |

Rotation is consistently good; most of the error is the scale drift of a single camera, which builds up across the
window joins and grows with route length and speed.

Reproduce (paths as on the author's machine; see `scripts/overnight.ps1` and `scripts/ablations.ps1` for the batch runs):

```
python kitti/offline.py --kitti KITTI/dataset --seq 04 --out outputs/bench/offline/seq04
python kitti/streaming.py --kitti KITTI/dataset --seq 04 --stride 2 --config L8 --out outputs/bench/stream/seq04
python kitti/benchmark/drift.py --kitti KITTI/dataset --runs outputs/bench/offline --out outputs/bench/drift
python kitti/benchmark/build_results_page.py --bench outputs/bench --kitti KITTI/dataset --site site
```

## Data and licences

KITTI images and ground truth: Geiger, Lenz, Urtasun, CVPR 2012, CC BY-NC-SA 3.0. Solv3R weights: non-commercial
use. The scripts in this folder are under the repository's Apache-2.0 licence.
