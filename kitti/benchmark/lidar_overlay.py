"""Sanity check for depth_lidar.py: draw the projected LiDAR depth over the colour frame, next to Solv3R's depth.

  python kitti/benchmark/lidar_overlay.py --seq 07 --frame 400 --run outputs/bench/offline/seq07 --images ../kitti/dataset \
      --lidar "C:/Users/janak/OneDrive/Documents/GitHub/dataset" --out outputs/bench/depth/overlay_07_000400.png
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from depth_lidar import lidar_depth, read_calib  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--frame", type=int, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--lidar", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = np.array(Image.open(os.path.join(a.images, "sequences", a.seq, "image_2", f"{a.frame:06d}.png")).convert("RGB"))
    H, W = img.shape[:2]
    P2, Tr = read_calib(os.path.join(a.lidar, "sequences", a.seq, "calib.txt"))
    gt = lidar_depth(os.path.join(a.lidar, "sequences", a.seq, "velodyne", f"{a.frame:06d}.bin"), P2, Tr, H, W, 80)
    npz = np.load(os.path.join(a.run, "solve.npz"))
    i = [str(n) for n in npz["names"]].index(f"{a.frame:06d}.png")
    scale = json.load(open(os.path.join(a.run, "run.json")))["scores"]["sim3_scale"]
    pred = F.interpolate(torch.from_numpy(npz["depth"][i].astype(np.float32))[None, None], size=(H, W),
                         mode="bilinear", align_corners=False)[0, 0].numpy()
    m = gt > 0
    pred_a = pred * np.median(gt[m]) / np.median(pred[m])
    v, u = np.nonzero(m)
    fig, ax = plt.subplots(3, 1, figsize=(12, 10))
    ax[0].imshow(img); ax[0].scatter(u, v, c=gt[m], s=1, cmap="turbo", vmin=0, vmax=40)
    ax[0].set_title(f"KITTI {a.seq} frame {a.frame}: LiDAR projected into image_2 (colour = depth, 0-40 m)")
    ax[1].imshow(pred_a, cmap="turbo", vmin=0, vmax=40); ax[1].set_title("Solv3R depth (median-scaled to LiDAR), same colours")
    rel = np.zeros((H, W)); rel[m] = (pred_a[m] - gt[m]) / gt[m]
    ax[2].imshow(img, alpha=0.35); sc = ax[2].scatter(u, v, c=rel[m], s=1, cmap="coolwarm", vmin=-0.3, vmax=0.3)
    ax[2].set_title("relative error at LiDAR pixels (blue: Solv3R too near, red: too far; +-30 %)")
    fig.colorbar(sc, ax=ax[2], fraction=0.02)
    for x in ax:
        x.axis("off")
    fig.savefig(a.out, dpi=100, bbox_inches="tight")
    print(f"{a.out}: {m.sum()} LiDAR px, median |rel err| {np.median(np.abs(rel[m])):.3f}, sim3 scale {scale:.2f}")


if __name__ == "__main__":
    main()
