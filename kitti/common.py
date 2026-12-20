"""Shared helpers for the KITTI tools: Solv3R's precision switch (fp16 on pre-Ampere GPUs), KITTI pose files,
Sim(3) alignment, the KITTI odometry scores and trajectory plots."""
import contextlib

import numpy as np
import torch

import solv3r.model as solv3r_model
import solv3r.streaming as solv3r_streaming


# ---------------------------------------------------------------------- precision
def set_precision(mode, device):
    """Replaces Solv3R's bf16 autocast with the chosen precision. Returns the precision used."""
    cuda = device.type == "cuda"
    if mode == "auto":
        mode = ("bf16" if torch.cuda.get_device_capability(device)[0] >= 8 else "fp16") if cuda else "fp32"
    if mode in ("bf16", "fp16") and not cuda:
        print(f"[precision] {mode} needs a CUDA GPU; using fp32 on the CPU")
        mode = "fp32"
    if mode == "bf16" and torch.cuda.get_device_capability(device)[0] < 8:
        print("[precision] WARNING: bf16 on a GPU older than Ampere is emulated and its attention needs memory that grows "
              "with the square of the tokens; expect it to be slow and to run out of memory. Use --precision fp16.")
    if mode == "fp32":
        def autocast():
            return contextlib.nullcontext()
    else:
        dtype = torch.bfloat16 if mode == "bf16" else torch.float16

        def autocast():
            return torch.autocast("cuda", dtype=dtype, cache_enabled=False)
    if mode == "fp16":                                   # keep fp16 matmul reductions in fp32 (fewer overflows)
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    solv3r_model.autocast = autocast                     # model.encode / step / decode look this name up at call time
    solv3r_streaming.autocast = autocast                 # streaming.py imported its own reference
    return mode

# ---------------------------------------------------------------------- scores
def umeyama(src, dst):
    """Similarity (s, R, t) minimising |dst - (s R src + t)|^2 over points src, dst (N, 3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var) if var > 0 else 1.0
    return s, R, mu_d - s * R @ mu_s


def align_sim3(pred, gt):
    """pred, gt (N, 4, 4) camera-to-world -> pred in the ground-truth frame and scale, and the scale."""
    s, R, t = umeyama(pred[:, :3, 3], gt[:, :3, 3])
    out = pred.copy()
    out[:, :3, :3] = R[None] @ pred[:, :3, :3]
    out[:, :3, 3] = s * pred[:, :3, 3] @ R.T + t
    return out, s


def kitti_relative_errors(pred, gt, step=10, lengths=(100, 200, 300, 400, 500, 600, 700, 800)):
    """KITTI odometry devkit metric: mean translation error (%) and rotation error (deg / 100 m) over all sub-sequences
    of 100..800 m, starting every `step` frames. pred and gt (N, 4, 4), pred already scale-aligned."""
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1))])
    t_err, r_err = [], []
    for first in range(0, len(gt), step):
        for L in lengths:
            last = int(np.searchsorted(d, d[first] + L, side="right"))
            if last >= len(gt):
                continue
            dg = np.linalg.inv(gt[first]) @ gt[last]
            dp = np.linalg.inv(pred[first]) @ pred[last]
            e = np.linalg.inv(dp) @ dg
            r_err.append(np.arccos(np.clip(0.5 * (np.trace(e[:3, :3]) - 1), -1, 1)) / L)
            t_err.append(np.linalg.norm(e[:3, 3]) / L)
    if not t_err:
        return None, None                               # trajectory shorter than 100 m
    return 100 * float(np.mean(t_err)), 100 * float(np.degrees(np.mean(r_err)))


def score(pred, gt, step):
    aligned, s = align_sim3(pred, gt)
    ate = float(np.sqrt(((aligned[:, :3, 3] - gt[:, :3, 3]) ** 2).sum(1).mean()))
    t_rel, r_rel = kitti_relative_errors(aligned, gt, step=step)
    return dict(ate_m=ate, t_rel_percent=t_rel, r_rel_deg_per_100m=r_rel, sim3_scale=s), aligned


def read_kitti_poses(path):
    rows = np.loadtxt(path).reshape(-1, 3, 4)
    out = np.tile(np.eye(4), (len(rows), 1, 1))
    out[:, :3, :4] = rows
    return out


def write_kitti_poses(path, c2w):
    np.savetxt(path, c2w[:, :3, :4].reshape(-1, 12), fmt="%.6e")


def plot(path, gt, preds, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(gt[:, 0, 3], gt[:, 2, 3], "k-", lw=1.5, label="ground truth")
    for name, p in preds.items():
        ax.plot(p[:, 0, 3], p[:, 2, 3], lw=1, label=name)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_title(title)
    ax.legend()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return True


# ---------------------------------------------------------------------- Sim(3) from cameras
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
