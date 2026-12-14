# Solv3R on KITTI odometry: drive-through 3D reconstructions

**Live viewer:** https://janakadilshansendnayake.github.io/kitti-solv3r/
**Code:** the [`kitti/` folder on the `kitti-drive` branch](https://github.com/JanakaDilshanSendnayake/kitti-solv3r/tree/kitti-drive/kitti)

This `gh-pages` branch holds only the website: the viewer and the reconstruction data it shows. It is a fork of
[Solv3R](https://github.com/ubc-vision/solv3r) ([arXiv:2611.02857](https://arxiv.org/abs/2611.02857)).

Interactive 3D reconstructions of KITTI odometry sequences 00, 01, 03, 04, 06 and 07, made from a **single colour
camera** with Solv3R. The viewer can drive the recorded route (forward, backward, auto-drive), step outside to orbit
or fly around, and compare the estimated route with the KITTI ground truth.

## Method

- **Input:** the left colour camera (`image_2`), every 2nd frame (5 Hz). No lidar, no stereo, no IMU.
- **Reconstruction:** Solv3R offline mode on overlapping windows of 32 views (12 shared), 32 solver calls each, fp16 on
  an RTX 2070 Max-Q (8 GB). Each window is mapped onto the previous one by the similarity transform that best matches
  their shared cameras. No loop closure.
- **Alignment:** one Sim(3) transform per sequence to the KITTI ground truth, so the viewer shows metres. A monocular
  camera cannot recover absolute scale; the alignment supplies it.
- **Points:** each solved frame's depth, without depth edges, sky (segmentation mask) or points beyond 60 m, its most
  confident 85 %, 13,300 points per frame.

## Results

| Sequence | Route | Translation drift | Rotation drift | ATE | Main error source |
|---|---|---|---|---|---|
| 04 | 0.39 km, straight | 1.89 % | 0.26 °/100 m | 1.6 m | – |
| 07 | 0.69 km, loop | 4.45 % | 2.08 °/100 m | 7.3 m | loop does not close (~15–20 m) |
| 03 | 0.56 km, winding | 6.55 % | 0.81 °/100 m | 7.5 m | scale drift |
| 06 | 1.23 km, out and back | 6.64 % | 1.59 °/100 m | 18.0 m | ~7° heading error at each U-turn |
| 00 | 3.72 km, many loops | 11.63 % | 1.54 °/100 m | 62.7 m | scale shrinks ~4×, heading drift |
| 01 | 2.45 km, highway | 14.34 % | 0.78 °/100 m | 55.8 m | scale drift (fast, distant scenery) |

Rotation is consistently good; most of the error is the scale drift of a single camera, which grows with route length
and speed. With no loop closure, revisited streets (00, 06, 07) land in slightly different places and can appear
doubled. More detail, including how the 32-view windows were chosen, is in the code's
[README](https://github.com/JanakaDilshanSendnayake/kitti-solv3r/blob/kitti-drive/kitti/README.md).

## Layout

```
index.html, assets/         the viewer (three.js r160 bundled in assets/three/)
data/sequences.json         the sequence list
data/<seq>/meta.json        cameras, times, ground-truth path, scores, chunk table
data/<seq>/overview.bin     a light sample of the whole route
data/<seq>/chunks/*.bin     full-density points, ~50 solved frames per file
data/<seq>/frames/*.jpg     the camera image of each solved frame
```

Point files are little-endian, no header: `n × 3` uint16 positions (quantised to the box in `meta.json`), `n × 3`
uint8 colours, `n` uint16 frame indices. To view locally: `python -m http.server` in this folder, then open
http://localhost:8000.

## Credits and licences

See [NOTICE.md](NOTICE.md). In short: the data in `data/` is derived from KITTI and shared under CC BY-NC-SA 3.0;
Solv3R's weights are for non-commercial use; the viewer is MIT ([LICENSE](LICENSE)).
