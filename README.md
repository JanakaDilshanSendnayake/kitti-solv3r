# Solv3R on KITTI odometry: drive-through 3D reconstructions

**Live viewer:** https://janakadilshansendnayake.github.io/kitti-solv3r/
**Code:** the [`kitti/` folder on `main`](https://github.com/JanakaDilshanSendnayake/kitti-solv3r/tree/main/kitti)

This `gh-pages` branch holds only the website: the viewer and the reconstruction data it shows. It is a fork of
[Solv3R](https://github.com/ubc-vision/solv3r) ([arXiv:2611.02857](https://arxiv.org/abs/2611.02857)).

Interactive 3D reconstructions of KITTI odometry sequences 00, 01, 03, 04, 05, 06, 07, 09 and 10, made from a
**single colour camera** with Solv3R, and a benchmark on all eleven sequences 00–10 (`results.html`). The viewer can
drive the recorded route (forward, backward, auto-drive), step outside to orbit or fly around, and compare the
estimated route with the KITTI ground truth. Sequences 02 and 08 are in the benchmark only, to keep the site under
GitHub Pages' 1 GB limit.

## Method

- **Input:** the left colour camera (`image_2`), every 2nd frame (5 Hz). No lidar, no stereo, no IMU.
- **Reconstruction:** Solv3R offline mode on overlapping windows of 32 views (12 shared), fp16 on
  an RTX 2070 Max-Q (8 GB). Each window is mapped onto the previous one by the similarity transform that best matches
  their shared cameras. No loop closure.
- **Alignment:** one Sim(3) transform per sequence to the KITTI ground truth, so the viewer shows metres. A monocular
  camera cannot recover absolute scale; the alignment supplies it.
- **Points:** each solved frame's depth, without depth edges, sky (segmentation mask) or points beyond 60 m, its most
  confident 85 %, 13,300 points per frame (05: 9,000, for the size limit).

## Results

Benchmark protocol (frozen on a dev clip before any full run), all eleven sequences:

| Sequence | Translation drift | Rotation drift | ATE |
|---|---|---|---|
| 00 | 21.13 % | 1.61 °/100 m | 89.5 m |
| 01 | 9.80 % | 0.80 °/100 m | 35.1 m |
| 02 | 9.94 % | 1.82 °/100 m | 80.2 m |
| 03 | 5.39 % | 0.76 °/100 m | 5.7 m |
| 04 | 2.27 % | 0.37 °/100 m | 1.9 m |
| 05 | 9.60 % | 1.67 °/100 m | 38.1 m |
| 06 | 6.17 % | 1.44 °/100 m | 17.0 m |
| 07 | 9.52 % | 2.27 °/100 m | 16.8 m |
| 08 | 7.21 % | 1.82 °/100 m | 39.3 m |
| 09 | 14.72 % | 2.56 °/100 m | 70.6 m |
| 10 | 7.23 % | 1.93 °/100 m | 13.6 m |
| **Mean** | **9.36 %** | **1.55 °/100 m** | **37.1 m** |

Rotation is consistently good; most of the error is the scale drift of a single camera, which grows with route length
and speed. With no loop closure, revisited streets (00, 05, 06, 07) land in slightly different places and can appear
doubled. The benchmark page has the drift analysis, depth against LiDAR, streaming, published results and ablations;
the code's [README](https://github.com/JanakaDilshanSendnayake/kitti-solv3r/blob/kitti-drive/kitti/README.md) has
the settings study.

## Layout

```
index.html, assets/         the viewer (three.js r160 bundled in assets/three/)
results.html, assets/bench/ the benchmark page and its plots
data/sequences.json         the sequence list
data/<seq>/meta.json        cameras, times, ground-truth path, scores, chunk table
data/<seq>/overview.bin     a light sample of the whole route
data/<seq>/chunks/*.bin     full-density points, ~50 solved frames per file
data/<seq>/frames/*.jpg     the camera image of each solved frame
```

Point files are little-endian, no header: `n × 3` uint16 positions (quantised to the box in `meta.json`), then `n × 3`
uint8 colours. Points are grouped by frame; each file's `runs` in `meta.json` give `[frame, count]` pairs. To view locally: `python -m http.server` in this folder, then open
http://localhost:8000.

## Credits and licences

See [NOTICE.md](NOTICE.md). In short: the data in `data/` is derived from KITTI and shared under CC BY-NC-SA 3.0;
Solv3R's weights are for non-commercial use; the viewer is MIT ([LICENSE](LICENSE)).
