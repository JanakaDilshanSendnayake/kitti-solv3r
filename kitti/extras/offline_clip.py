"""Offline Solv3R on a KITTI clip: all chosen frames are solved TOGETHER (every frame sees every other), instead of
streaming them one at a time. Same fp16 switch, pose format and scores as streaming.py, so the numbers compare.

  python kitti/extras/offline_clip.py --kitti kitti/dataset --seq 00 --count 300 --out out/offline300
  python kitti/extras/offline_clip.py --kitti kitti/dataset --seq 00 --count 300 --stride 5 --out out/offline60   # 60 keyframes

Cost grows with the SQUARE of the number of frames (global attention), memory roughly linearly. The model was trained
on 4-64 views at once; more than that is outside its training range (it may or may not still help: measure).

Outputs in --out: poses.txt (KITTI format, model scale), run.json (scores), trajectory.png, and with --ply also
solve.ply / solve.npz (point cloud, depth, cameras).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import plot, read_kitti_poses, score, set_precision, write_kitti_poses  # noqa: E402
from solv3r import Solv3R, cameras_from_pose_enc, list_images, load_images  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kitti", required=True)
    ap.add_argument("--seq", default="00")
    ap.add_argument("--cam", default="image_2")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=300, help="frames of the clip (before --stride)")
    ap.add_argument("--stride", type=int, default=1, help="solve every stride-th frame of the clip")
    ap.add_argument("--calls", type=int, default=16, help="solver calls (paper offline default 16)")
    ap.add_argument("--precision", default="auto", choices=("auto", "fp16", "bf16", "fp32"))
    ap.add_argument("--ply", action="store_true", help="also decode depth and write solve.ply / solve.npz")
    ap.add_argument("--keep", type=float, default=0.9, help="with --ply: most confident share of points kept")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = torch.device("cuda")
    precision = set_precision(a.precision, device)
    folder = os.path.join(a.kitti, "sequences", a.seq, a.cam)
    all_paths = list_images(folder)
    paths = all_paths[a.start:a.start + a.count:a.stride]
    ids = [int(os.path.splitext(os.path.basename(p))[0]) for p in paths]
    gt_path = os.path.join(a.kitti, "poses", f"{a.seq}.txt")
    gt = read_kitti_poses(gt_path)[ids] if os.path.isfile(gt_path) else None
    print(f"{len(paths)} frames ({ids[0]}-{ids[-1]}, stride {a.stride}) | {a.calls} calls | {precision}")

    model = Solv3R.from_pretrained(device="cuda")
    images = load_images(paths)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        ctx = model.encode(images)
        z = model.solve(ctx, a.calls)
        pose_enc = model.decode_cameras(z, ctx)
    torch.cuda.synchronize()
    solve_s = time.time() - t0
    if isinstance(pose_enc, dict):
        pose_enc = pose_enc["pose_enc"]
    c2w, K = cameras_from_pose_enc(pose_enc, (ctx.H, ctx.W))
    c2w = c2w.numpy().astype(np.float64)
    if not np.isfinite(c2w).all():
        sys.exit("non-finite poses (fp16 overflow?): rerun with --precision fp32")
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"solved in {solve_s:.1f} s ({1000 * solve_s / len(paths):.0f} ms/frame), peak GPU {peak:.2f} GB")

    os.makedirs(a.out, exist_ok=True)
    write_kitti_poses(f"{a.out}/poses.txt", c2w)
    out = dict(frames=len(paths), first=ids[0], last=ids[-1], stride=a.stride, calls=a.calls, precision=precision,
               solve_s=round(solve_s, 1), peak_gpu_gb=round(peak, 2))
    if gt is not None:
        out["scores"], aligned = score(c2w, gt, step=max(1, 10 // a.stride))
        plot(f"{a.out}/trajectory.png", gt, {"Solv3R offline": aligned},
             f"KITTI {a.seq}: frames {ids[0]}-{ids[-1]} / {a.stride}, offline {a.calls} calls, {precision}")
    if a.ply:
        from solv3r.export import save_solve
        with torch.no_grad():
            pred = model.decode(z, ctx)
        save_solve(f"{a.out}/solve", images, pred, [os.path.basename(p) for p in paths], keep=a.keep)
        out["ply"] = "solve.ply"
    json.dump(out, open(f"{a.out}/run.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
