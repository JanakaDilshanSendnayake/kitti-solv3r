"""Run Solv3R streaming on a KITTI odometry sequence (e.g. 00), set up for 8 GB / pre-Ampere GPUs such as an RTX 2070.

Why this script instead of examples/streaming.py:
  * Solv3R runs in bfloat16. Turing GPUs (RTX 20xx, T4) have no fast bf16 path: PyTorch emulates the matmuls and its
    memory-efficient attention kernel does not accept bf16 below compute capability 8.0, so attention falls back to the
    plain kernel whose memory grows with the square of the tokens (out of memory after a few hundred KITTI frames).
    This script switches to float16 (or float32) on those GPUs: fp16 has tensor cores and the memory-efficient kernel.
  * It reads KITTI's layout, saves poses in KITTI format, and scores them against poses/XX.txt.
  * It prints speed, ETA and GPU memory as it goes, saves the poses every --save-every frames, and Ctrl-C stops the
    run and still saves the frames done so far.

After `pip install -e .` in the repository root, run from the repository root:

  python kitti/streaming.py --kitti /path/to/kitti/dataset --seq 00 --out outputs/kitti00 --max-frames 300   # quick test
  python kitti/streaming.py --kitti /path/to/kitti/dataset --seq 00 --out outputs/kitti00                    # full sequence

KITTI odometry layout expected (the official "data_odometry_color" + "data_odometry_poses" downloads):
  <kitti>/sequences/00/image_2/000000.png ...   left colour camera (or image_0/ from the greyscale download; see --cam)
  <kitti>/poses/00.txt                          ground truth (optional; sequences 00-10 only)

Outputs in --out:
  poses_arrival.txt   camera-to-world of each frame when it arrived (the online answer), KITTI format, model scale
  poses_refined.txt   the same after the frame left the recent window (its last update)
  run.json            settings, GPU, timing, peak memory and scores (ATE and KITTI t_rel / r_rel after Sim(3) alignment)
  trajectory.png      bird's-eye view against the ground truth (needs matplotlib)
  depth.npz           depth on arrival at the model resolution (only with --depth)
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import plot, read_kitti_poses, score, set_precision, write_kitti_poses  # noqa: E402,F401
from solv3r import PRESETS, Solv3R, StreamingSolver, list_images, load_images  # noqa: E402


def load_model(checkpoint, device):
    return Solv3R.from_pretrained(checkpoint, device=device)


# ---------------------------------------------------------------------- run
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kitti", help="KITTI odometry root (holds sequences/ and poses/)")
    ap.add_argument("--seq", default="00")
    ap.add_argument("--cam", default="auto", choices=("auto", "image_2", "image_0", "image_3", "image_1"),
                    help="camera folder; auto: image_2 (left colour) if present, else image_0 (left greyscale)")
    ap.add_argument("--images", help="instead of --kitti: a folder of frames")
    ap.add_argument("--gt", help="instead of --kitti: a KITTI-format ground-truth pose file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="L8", choices=("L8", "L4", "S4"),
                    help="paper Table 8 settings: L8 most accurate, S4 fastest and smallest")
    ap.add_argument("--precision", default="auto", choices=("auto", "fp16", "bf16", "fp32"),
                    help="auto: bf16 on Ampere or newer, fp16 on older GPUs (as the RTX 20xx)")
    ap.add_argument("--start", type=int, default=0, help="first frame")
    ap.add_argument("--stride", type=int, default=1, help="use every stride-th frame (KITTI is 10 Hz)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--memory-stride", default="auto", help="auto (as examples/streaming.py; 16 for long sequences) or a number")
    ap.add_argument("--depth", action="store_true", help="also keep the depth of every frame on arrival (more RAM)")
    ap.add_argument("--checkpoint", default=None, help="a .safetensors file (default: the released weights)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=500, help="save the poses so far every this many frames")
    a = ap.parse_args(argv)

    if a.images:
        folder, gt_path = a.images, a.gt
    elif a.kitti:
        seq_dir = os.path.join(a.kitti, "sequences", a.seq)
        cam = a.cam if a.cam != "auto" else ("image_2" if os.path.isdir(os.path.join(seq_dir, "image_2")) else "image_0")
        folder = os.path.join(seq_dir, cam)
        if cam in ("image_0", "image_1"):
            print(f"[data] using greyscale {cam}: frames are copied to 3 channels; the model was trained on colour images")
        gt_path = a.gt or os.path.join(a.kitti, "poses", f"{a.seq}.txt")
    else:
        ap.error("give --kitti (with --seq) or --images")
    all_paths = list_images(folder)
    # --start / --stride / --max-frames count FRAME NUMBERS (000123.png -> 123), not positions in the folder: a folder
    # downloaded with download.py --stride 2 holds only even frames, and must give the same frames as offline.py
    try:
        nums = [int(os.path.splitext(os.path.basename(p))[0]) for p in all_paths]
        idx = [i for i, f in enumerate(nums) if f >= a.start and (f - a.start) % a.stride == 0]
    except ValueError:                                   # not numbered: fall back to positions
        idx = list(range(a.start, len(all_paths), a.stride))
    idx = idx[:a.max_frames]
    paths = [all_paths[i] for i in idx]
    gt = None
    if gt_path and os.path.isfile(gt_path):
        gt_all = read_kitti_poses(gt_path)
        # match by the frame number in the file name (000123.png -> row 123), so a partial download still scores
        try:
            frame_ids = [int(os.path.splitext(os.path.basename(p))[0]) for p in paths]
        except ValueError:
            frame_ids = idx if len(gt_all) == len(all_paths) else None
        if frame_ids is None or max(frame_ids) >= len(gt_all):
            print(f"[gt] {gt_path} has {len(gt_all)} poses, which do not cover these images: not scoring")
        else:
            gt = gt_all[frame_ids]
            if len(gt_all) != len(all_paths):
                print(f"[gt] {len(all_paths)} of {len(gt_all)} frames present; scoring frames "
                      f"{frame_ids[0]}-{frame_ids[-1]} against their ground-truth rows")

    if a.device == "cuda" and not torch.cuda.is_available():
        sys.exit("no CUDA GPU visible to PyTorch: check `python -c \"import torch; print(torch.cuda.is_available())\"` "
                 "(a CPU-only PyTorch build is a common cause), or pass --device cpu for a very slow test")
    device = torch.device(a.device)
    precision = set_precision(a.precision, device)
    gpu = ""
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        gpu = f"{p.name} (compute {p.major}.{p.minor}, {p.total_memory / 2 ** 30:.1f} GB)"
        torch.cuda.reset_peak_memory_stats(device)
    print(f"{len(paths)} frames from {folder} | config {a.config} | {precision} | {gpu or 'CPU'}")

    model = load_model(a.checkpoint, device)
    size = tuple(load_images(paths[:1]).shape[-2:])
    cfg = PRESETS[a.config]
    mstride = (min(cfg.memory_stride, max(1, -(-len(paths) // cfg.memory))) if a.memory_stride == "auto"
               else int(a.memory_stride))
    cfg = dataclasses.replace(cfg, memory_stride=mstride)
    if len(paths) < cfg.anchors:
        sys.exit(f"need at least {cfg.anchors} frames for {a.config}")
    solver = StreamingSolver(model, cfg, depth=a.depth)
    os.makedirs(a.out, exist_ok=True)
    info = dict(frames_requested=len(paths), folder=folder, config=a.config, memory_stride=mstride, precision=precision,
                gpu=gpu, model_size=list(size), start=a.start, stride=a.stride, weights=getattr(model, "source", ""))

    def peak_gb():
        return torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else 0.0

    def save(final):
        res = solver.result()
        T = len(res.c2w)
        write_kitti_poses(f"{a.out}/poses_arrival.txt", res.c2w)
        write_kitti_poses(f"{a.out}/poses_refined.txt", res.c2w_exit)
        out = dict(info, frames_done=T, finished=final, wall_s=round(time.time() - t0, 1),
                   ms_per_frame_solver=round(res.ms_per_frame, 1),
                   ms_per_frame_wall=round(1000 * (time.time() - t0) / T, 1), peak_gpu_gb=round(peak_gb(), 2),
                   memory_refreshes=int(sum(res.refreshed)))
        if final and gt is not None:
            g = gt[:T]
            step = max(1, 10 // a.stride)
            out["scores_arrival"], al_a = score(res.c2w, g, step)
            out["scores_refined"], al_r = score(res.c2w_exit, g, step)
            if plot(f"{a.out}/trajectory.png", g, {"Solv3R on arrival": al_a, "Solv3R refined": al_r},
                    f"KITTI {a.seq}: {T} frames, {a.config}, {precision}"):
                out["plot"] = "trajectory.png"
        if final and a.depth:
            np.savez_compressed(f"{a.out}/depth.npz", depth=res.depth.astype(np.float16),
                                depth_conf=res.depth_conf.astype(np.float16), K=res.intrinsics)
        json.dump(out, open(f"{a.out}/run.json", "w"), indent=1)
        return out

    t0 = time.time()
    stopped = False
    try:
        for i, path in enumerate(paths):
            solver.push(load_images([path], size)[0])
            t = solver.t
            if t >= cfg.anchors - 1 and not torch.isfinite(solver.C[t]).all():
                sys.exit(f"frame {t}: the pose is not finite (an fp16 overflow?). Rerun with --precision fp32.")
            if (i + 1) % a.log_every == 0 or i + 1 == len(paths):
                el = time.time() - t0
                eta = el / (i + 1) * (len(paths) - i - 1)
                print(f"frame {i + 1}/{len(paths)}  {1000 * el / (i + 1):.0f} ms/frame  ETA {eta / 60:.1f} min  "
                      f"peak GPU {peak_gb():.2f} GB  refreshes {sum(solver.refreshed)}", flush=True)
            if a.save_every and (i + 1) % a.save_every == 0 and i + 1 < len(paths):
                save(final=False)
    except KeyboardInterrupt:
        stopped = True
        print(f"\nstopped after {solver.t + 1} frames; saving those")
    except torch.cuda.OutOfMemoryError:
        sys.exit(f"out of GPU memory at frame {solver.t + 1} (peak {peak_gb():.2f} GB). Try --config S4, close other "
                 "programs using the GPU, or check that --precision is not bf16 on this GPU.")
    if solver.t + 1 < cfg.anchors:
        sys.exit("stopped before the anchor frames were solved: nothing to save")
    out = save(final=True)
    print(json.dumps({k: v for k, v in out.items() if k.startswith(("scores", "ms_", "peak", "frames", "memory_"))},
                     indent=1))
    if stopped:
        print("(partial run: the scores cover the frames done)")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
