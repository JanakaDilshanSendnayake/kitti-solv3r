"""Offline Solv3R over a WHOLE KITTI sequence, in overlapping windows that are chained together.

A 4,541-frame sequence cannot be solved at once: cost grows with the square of the views, and the model's training solves
have at most 64 views (on the dev clip, 32-view windows beat one 150-view solve: t_rel 3.2 % vs 4.5 %; see PROTOCOL.md).
So the sequence is cut into
windows of --window views overlapping by --overlap views; each is solved on its own, then mapped into the frame of the
previous one by the similarity (rotation, translation, scale) that best matches the cameras they share (rotations
averaged over the overlap; scale and translation from the camera centres). Each frame keeps the solve of the window it
sits most centrally in. Like any visual odometry without loop closure, the chain drifts over kilometres.

  python offline_windowed.py --kitti kitti/dataset --seq 00 --out out/seq00
  python offline_windowed.py --kitti kitti/dataset --seq 00 --count 300 --out out/test_win

Frames are picked by their number (every --stride-th from --start), so a folder downloaded with kitti_seq.py --stride 2
works with the default --stride 2. Writes <out>/solve.npz (c2w, K, depth, depth_conf, names: as offline_kitti.py --ply),
poses.txt (KITTI format, in the first window's model scale), run.json (settings, windows, timing, scores) and
trajectory.png.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_kitti import plot, read_kitti_poses, score, set_precision, write_kitti_poses  # noqa: E402
from solv3r import Solv3R, cameras_from_pose_enc, cameras_from_rays, list_images, load_images  # noqa: E402


def windows(n, size, overlap):
    """[(a, b)] covering 0..n, each `size` long (the last one ends at n), consecutive ones sharing >= overlap frames."""
    if n <= size:
        return [(0, n)]
    out, a = [], 0
    while True:
        b = min(a + size, n)
        out.append((max(0, b - size), b))
        if b == n:
            return out
        a += size - overlap


def sim3_from_cameras(c2w_local, c2w_global):
    """(s, R, t) with global ~ s R local + t, from N >= 2 cameras seen in both: R averages the rotations (robust on
    straight roads, where the camera centres are nearly collinear), s and t fit the centres."""
    M = np.einsum("nij,nkj->ik", c2w_global[:, :3, :3], c2w_local[:, :3, :3])      # sum Rg Rl^T
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    cl = c2w_local[:, :3, 3] @ R.T
    cg = c2w_global[:, :3, 3]
    dl, dg = cl - cl.mean(0), cg - cg.mean(0)
    s = float((dl * dg).sum() / max((dl ** 2).sum(), 1e-12))
    return s, R, cg.mean(0) - s * cl.mean(0)


def apply_sim3(c2w, s, R, t):
    out = c2w.copy()
    out[:, :3, :3] = R[None] @ c2w[:, :3, :3]
    out[:, :3, 3] = s * c2w[:, :3, 3] @ R.T + t
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kitti", required=True)
    ap.add_argument("--seq", default="00")
    ap.add_argument("--cam", default="image_2")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=None, help="frames of the sequence to cover (before --stride)")
    ap.add_argument("--stride", type=int, default=2)
    # defaults from a sweep on KITTI 00 frames 0-299 (every 2nd): windows of 24-32 views beat 16 (too little context)
    # and larger windows (48-64 did worse for reasons not established; 150 is beyond the 64-view training maximum).
    # Calls and cameras: frozen on the same clip (kitti/PROTOCOL.md). These defaults ARE the frozen benchmark settings.
    ap.add_argument("--window", type=int, default=32, help="views solved together")
    ap.add_argument("--overlap", type=int, default=12, help="views shared by consecutive windows")
    ap.add_argument("--calls", type=int, default=16)
    ap.add_argument("--cameras", default="head", choices=("head", "rays"),
                    help="head: the camera head's pose_enc; rays: cameras fitted to the predicted rays, weighted by depth "
                         "confidence (the repo's eval/offline.py protocol)")
    ap.add_argument("--join-trim", type=int, default=0,
                    help="ablation (not part of the frozen protocol): fit each join on the middle of the overlap only, "
                         "dropping this many views at each end (frames at window edges may carry inflated translations)")
    ap.add_argument("--precision", default="auto", choices=("auto", "fp16", "bf16", "fp32"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not 2 <= a.overlap < a.window:
        ap.error("need 2 <= --overlap < --window")

    device = torch.device("cuda")
    precision = set_precision(a.precision, device)
    folder = os.path.join(a.kitti, "sequences", a.seq, a.cam)
    end = a.start + a.count if a.count else None
    paths = [p for p in list_images(folder)
             if (i := int(os.path.splitext(os.path.basename(p))[0])) >= a.start and (end is None or i < end)
             and (i - a.start) % a.stride == 0]
    ids = [int(os.path.splitext(os.path.basename(p))[0]) for p in paths]
    n = len(paths)
    if n < 4:
        sys.exit(f"only {n} frames found in {folder}")
    wins = windows(n, a.window, a.overlap)
    print(f"seq {a.seq}: {n} frames ({ids[0]}-{ids[-1]}, every {a.stride}) | {len(wins)} windows of {a.window} "
          f"(overlap {a.overlap}) | {a.calls} calls | {precision}")

    model = Solv3R.from_pretrained(device="cuda")
    H = W = None
    c2w = np.zeros((n, 4, 4))
    K = np.zeros((n, 3, 3))
    depth = conf = None
    prev = None                                          # (a, b, aligned c2w of the previous window)
    log, raw, t0 = [], [], time.time()
    torch.cuda.reset_peak_memory_stats()
    for k, (wa, wb) in enumerate(wins):
        tw = time.time()
        images = load_images(paths[wa:wb])
        with torch.no_grad():
            ctx = model.encode(images)
            z = model.solve(ctx, a.calls)
            pred = model.decode(z, ctx)
        hw = tuple(pred["depth"].shape[1:3])
        if a.cameras == "rays":
            cw, Kw = cameras_from_rays(pred["rays"], pred["depth_conf"])
        else:
            cw, Kw = cameras_from_pose_enc(pred["pose_enc"], hw)
        cw = cw.detach().float().cpu().numpy().astype(np.float64)
        Kw = Kw.detach().float().cpu().numpy().astype(np.float64)
        dw = pred["depth"][..., 0].float().cpu().numpy()
        fw = pred["depth_conf"].float().cpu().numpy()
        del pred, z, ctx
        torch.cuda.empty_cache()
        if not np.isfinite(cw).all() or not np.isfinite(dw).all():
            sys.exit(f"window {k}: non-finite output (fp16 overflow?); rerun with --precision fp32")
        if depth is None:
            H, W = hw
            depth = np.zeros((n, H, W), np.float16)
            conf = np.zeros((n, H, W), np.float16)

        if prev is None:
            s, R, t = 1.0, np.eye(3), np.zeros(3)
            keep_from = wa
        else:
            pa, pb, pc2w = prev
            ov = range(wa, pb)                            # frames both windows solved
            if a.join_trim and len(ov) > 2 * a.join_trim + 2:      # ablation: drop the overlap's edge views
                ov = range(wa + a.join_trim, pb - a.join_trim)
            s, R, t = sim3_from_cameras(cw[[i - wa for i in ov]], pc2w[[i - pa for i in ov]])
            keep_from = (wa + pb) // 2                    # the earlier half of the overlap stays with the previous window
        aligned = apply_sim3(cw, s, R, t)
        raw.append(dict(a=wa, b=wb, c2w=cw, s=s, R=R, t=t))     # for the drift analysis (windows.npz); no effect here
        sl = slice(keep_from, wb)
        c2w[sl] = aligned[keep_from - wa:]
        K[sl] = Kw[keep_from - wa:]
        depth[sl] = (dw[keep_from - wa:] * s).astype(np.float16)
        conf[sl] = fw[keep_from - wa:].astype(np.float16)
        prev = (wa, wb, aligned)

        el = time.time() - tw
        # s maps this window into the already-placed map, so it is its scale relative to the FIRST window (not to the
        # previous one); the change at this join is s_k / s_(k-1)
        log.append(dict(window=k, frames=[ids[wa], ids[wb - 1]], views=wb - wa, scale_to_map=round(s, 5),
                        scale_join=round(s / raw[-2]["s"], 5) if k else 1.0, seconds=round(el, 1)))
        done = time.time() - t0
        print(f"  window {k + 1}/{len(wins)}: frames {ids[wa]}-{ids[wb - 1]} ({wb - wa} views) {el:.0f} s, "
              f"scale {s:.3f} | elapsed {done / 60:.1f} min, ETA {done / (k + 1) * (len(wins) - k - 1) / 60:.1f} min")

    os.makedirs(a.out, exist_ok=True)
    names = [os.path.basename(p) for p in paths]
    np.savez(f"{a.out}/solve.npz", c2w=c2w.astype(np.float32), K=K.astype(np.float32), depth=depth,
             depth_conf=conf, names=np.array(names))
    write_kitti_poses(f"{a.out}/poses.txt", c2w)
    # each window's raw solve (before joining) and its join transform, for the scale-drift analysis
    np.savez(f"{a.out}/windows.npz", ids=np.array(ids), a=np.array([w["a"] for w in raw]),
             b=np.array([w["b"] for w in raw]), c2w=np.concatenate([w["c2w"] for w in raw]).astype(np.float64),
             s=np.array([w["s"] for w in raw]), R=np.stack([w["R"] for w in raw]), t=np.stack([w["t"] for w in raw]))
    out = dict(seq=a.seq, frames=n, first=ids[0], last=ids[-1], stride=a.stride, window=a.window,
               overlap=a.overlap, calls=a.calls, cameras=a.cameras, join_trim=a.join_trim, precision=precision,
               seconds=round(time.time() - t0, 1),
               peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), windows=log)
    gt_path = os.path.join(a.kitti, "poses", f"{a.seq}.txt")
    if os.path.isfile(gt_path):
        gt = read_kitti_poses(gt_path)[ids]
        out["scores"], aligned = score(c2w, gt, step=max(1, 10 // a.stride))
        plot(f"{a.out}/trajectory.png", gt, {"Solv3R windowed offline": aligned},
             f"KITTI {a.seq}: frames {ids[0]}-{ids[-1]} / {a.stride}, {len(wins)} windows of {a.window}")
    json.dump(out, open(f"{a.out}/run.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "windows"}, indent=1))


if __name__ == "__main__":
    main()
