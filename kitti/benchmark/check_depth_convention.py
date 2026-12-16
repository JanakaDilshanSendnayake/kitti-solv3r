"""Is Solv3R's depth z-depth (along the optical axis) or distance along each pixel's ray? Checked on a few frames.

  python kitti/benchmark/check_depth_convention.py --frames ../kitti/dataset/sequences/04/image_2 --device cpu

world_points = ray origin + ray direction x depth. Express each ray direction in its own camera's frame (cameras fitted
to the rays): if its z component is 1 everywhere, depth is z-depth; if its norm is 1, depth is distance along the ray.
Also checks that unprojecting depth with the fitted K and camera gives world_points back.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from run_kitti import set_precision  # noqa: E402
from solv3r import Solv3R, cameras_from_rays, list_images, load_images  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    set_precision("auto", device)
    paths = list_images(a.frames)[:a.n * 4:4]
    model = Solv3R.from_pretrained(device=a.device)
    images = load_images(paths)
    with torch.no_grad():
        ctx = model.encode(images)
        z = model.solve(ctx, 16)
        pred = model.decode(z, ctx)
    rays = pred["rays"].float().cpu()                       # (S, H, W, 6): direction (0:3), origin (3:6)
    depth = pred["depth"][..., 0].float().cpu()
    wp = pred["world_points"].float().cpu()
    c2w, K = cameras_from_rays(pred["rays"], pred["depth_conf"])
    c2w, K = c2w.float().cpu(), K.float().cpu()
    S, H, W = depth.shape
    d_cam = torch.einsum("sji,shwj->shwi", c2w[:, :3, :3], rays[..., :3])      # R^T d: direction in camera frame
    print(f"{S} views of {H}x{W}")
    print(f"ray direction in camera frame: z component  median {d_cam[..., 2].median():.4f}  "
          f"[p1 {d_cam[..., 2].quantile(0.01):.4f}, p99 {d_cam[..., 2].quantile(0.99):.4f}]")
    print(f"                               norm         median {d_cam.norm(dim=-1).median():.4f}  "
          f"[p1 {d_cam.norm(dim=-1).quantile(0.01):.4f}, p99 {d_cam.norm(dim=-1).quantile(0.99):.4f}]")
    # unproject depth as z-depth with the fitted cameras and compare with world_points
    v, u = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    for name, off in (("pixel corners", 0.0), ("pixel centres", 0.5)):
        x = (u + off - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None] * depth
        y = (v + off - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None] * depth
        cam = torch.stack([x, y, depth], -1)
        world = torch.einsum("sij,shwj->shwi", c2w[:, :3, :3], cam) + c2w[:, None, None, :3, 3]
        rel = (world - wp).norm(dim=-1) / wp.sub(c2w[:, None, None, :3, 3]).norm(dim=-1).clamp_min(1e-6)
        print(f"unproject as z-depth ({name}): relative error vs world_points  median {rel.median():.4f}  p95 {rel.quantile(0.95):.4f}")


if __name__ == "__main__":
    main()
