# Notices

## KITTI Vision Benchmark Suite

The camera images, ground-truth poses and everything in `data/` derived from them come from the KITTI odometry
benchmark:

> A. Geiger, P. Lenz, R. Urtasun. *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite.* CVPR 2012.
> https://www.cvlibs.net/datasets/kitti/

KITTI is published under the Creative Commons Attribution-NonCommercial-ShareAlike 3.0 licence
(https://creativecommons.org/licenses/by-nc-sa/3.0/). The derived data in `data/` (point clouds, camera trajectories,
resized camera images) is shared under the same licence, for non-commercial use only.

## Solv3R

Reconstructions were made with Solv3R (https://github.com/ubc-vision/solv3r, arXiv:2611.02857). Its code is under the
Apache License 2.0; its pretrained weights are released for non-commercial use (see the Solv3R repository's licence
files). This branch contains no Solv3R code or weights.

## three.js

`assets/three/` holds three.js r160 (https://threejs.org), MIT licence, see `assets/three/LICENSE`.

## This branch

The viewer (`index.html`, `assets/viewer.js`, `assets/viewer.css`) is under the MIT licence in `LICENSE`. The scripts
that made the data are on the `kitti-drive` branch (`kitti/`), under the repository's Apache-2.0 licence.
