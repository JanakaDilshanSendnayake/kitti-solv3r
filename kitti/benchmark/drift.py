"""Where does the scale drift come from: inside each window (the model) or at the joins between windows?

  python kitti/benchmark/drift.py --kitti ../kitti/dataset --runs outputs/bench/offline --out outputs/bench/drift

Reads each run's windows.npz (raw window solves and their join transforms, from offline_windowed.py) and run.json.
Ground truth is used here for analysis only, never in the pipeline.

Per window k (skipping windows where the camera moves < --min-move m, whose scale is undefined):
  g_k   true metres per model unit of the RAW window: Sim(3) fit of its cameras to their ground truth
  ate_k ATE of that fit: Solv3R alone, no joins
  s_k   the join scale that placed the window in the map (scale_to_map)
  D_k = s_k / (g_k / g_1): chain drift, D_1 = 1; D_k = 0.25 means the map has shrunk 4x by window k
  e_k = ln D_k - ln D_(k-1): the scale error added by join k
Writes drift.json, drift_vs_distance.png (all sequences), height_error.png (estimated minus true camera height).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from run_kitti import align_sim3, read_kitti_poses, umeyama  # noqa: E402


def window_fit(c2w, gt):
    """Sim(3) of a raw window to its ground truth: (scale g, ate)."""
    s, R, t = umeyama(c2w[:, :3, 3], gt[:, :3, 3])
    est = s * c2w[:, :3, 3] @ R.T + t
    return s, float(np.sqrt(((est - gt[:, :3, 3]) ** 2).sum(1).mean()))


def analyse(run_dir, kitti, min_move, stationary):
    r = json.load(open(os.path.join(run_dir, "run.json")))
    w = np.load(os.path.join(run_dir, "windows.npz"))
    seq, ids = r["seq"], w["ids"]
    gt = read_kitti_poses(os.path.join(kitti, "poses", f"{seq}.txt"))[ids]
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1))])
    offs = np.concatenate([[0], np.cumsum(w["b"] - w["a"])])
    rows = []
    for k in range(len(w["s"])):
        a, b = int(w["a"][k]), int(w["b"][k])
        raw = w["c2w"][offs[k]:offs[k + 1]]
        g_gt = gt[a:b]
        move = float(np.linalg.norm(g_gt[-1, :3, 3] - g_gt[0, :3, 3]))
        row = dict(k=k, frames=[int(ids[a]), int(ids[b - 1])], dist_m=float(dist[(a + b) // 2]), move_m=move,
                   s=float(w["s"][k]))
        if move >= min_move:
            row["g"], row["ate"] = window_fit(raw, g_gt)
        if k:                                          # how far the car moved across the overlap with window k-1
            pb = int(w["b"][k - 1])
            row["overlap_move_m"] = float(dist[pb - 1] - dist[a]) if pb > a else 0.0
        rows.append(row)
    valid = [x for x in rows if "g" in x]
    # map units per true metre at window k is s_k / g_k; drift is that relative to the first scored window
    for x in valid:
        x["D"] = (x["s"] / x["g"]) / (valid[0]["s"] / valid[0]["g"])
    e = []
    for p, x in zip(valid, valid[1:]):
        x["e"] = float(np.log(x["D"]) - np.log(p["D"]))
        e.append(x["e"])
    e = np.array(e)
    n = len(e)
    stat = [x for x in valid[1:] if x.get("overlap_move_m", 99) < stationary]
    # overall: the whole aligned trajectory's height error (F6)
    pose = read_kitti_poses(os.path.join(run_dir, "poses.txt"))
    al, _ = align_sim3(pose, gt)
    summary = dict(
        seq=seq, windows=len(rows), windows_scored=len(valid),
        median_window_ate_m=float(np.median([x["ate"] for x in valid])) if valid else None,
        D_last=float(valid[-1]["D"]) if valid else None,
        D_min=float(min(x["D"] for x in valid)) if valid else None, D_max=float(max(x["D"] for x in valid)) if valid else None,
        join_log_err_mean=float(e.mean()) if n else None, join_log_err_std=float(e.std(ddof=1)) if n > 1 else None,
        join_share_negative=float((e < 0).mean()) if n else None,
        join_bias_significant=bool(n > 1 and abs(e.mean()) > 2 * e.std(ddof=1) / np.sqrt(n)),
        stationary_joins=len(stat),
        stationary_mean_abs_e=float(np.mean([abs(x["e"]) for x in stat])) if stat else None,
        moving_mean_abs_e=float(np.mean([abs(x["e"]) for x in valid[1:] if x not in stat])) if n else None,
        height_err_m=dict(start=float(al[0, 1, 3] - gt[0, 1, 3]), end=float(al[-1, 1, 3] - gt[-1, 1, 3]),
                          rms=float(np.sqrt(((al[:, 1, 3] - gt[:, 1, 3]) ** 2).mean()))),
    )
    return summary, rows, dict(dist=dist.tolist(), dh=(al[:, 1, 3] - gt[:, 1, 3]).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kitti", required=True)
    ap.add_argument("--runs", required=True, help="folder with one seqXX sub-folder per sequence")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-move", type=float, default=5.0, help="skip windows moving less than this (m)")
    ap.add_argument("--stationary", type=float, default=1.0, help="joins whose overlap moves less than this (m)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    results, curves = {}, {}
    for d in sorted(glob.glob(os.path.join(a.runs, "seq*"))):
        if not os.path.isfile(os.path.join(d, "windows.npz")):
            continue
        summary, rows, h = analyse(d, a.kitti, a.min_move, a.stationary)
        results[summary["seq"]] = dict(summary=summary, windows=rows)
        curves[summary["seq"]] = (rows, h)
        s = summary
        print(f"seq {s['seq']}: {s['windows_scored']}/{s['windows']} windows | window ATE median {s['median_window_ate_m']:.2f} m"
              f" | D last {s['D_last']:.2f} (range {s['D_min']:.2f}-{s['D_max']:.2f}) | join ln-err mean "
              f"{s['join_log_err_mean']:+.4f} sd {s['join_log_err_std']:.4f} neg {s['join_share_negative']:.0%}"
              f"{' BIAS' if s['join_bias_significant'] else ''} | stationary joins {s['stationary_joins']}"
              f" | height err end {s['height_err_m']['end']:+.1f} m")
    json.dump(results, open(os.path.join(a.out, "drift.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (seq, (rows, _)) in enumerate(sorted(curves.items())):
        v = [x for x in rows if "D" in x]
        ax.plot([x["dist_m"] / 1000 for x in v], [x["D"] for x in v], label=seq, color=cmap(i), lw=1.6)
    ax.axhline(1, color="0.5", lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("distance driven (km)"); ax.set_ylabel("chain scale drift $D_k$ (log)")
    ax.set_title("Scale drift of the joined map (1 = no drift; 0.5 = map shrunk 2x)")
    ax.legend(ncol=2, fontsize=8, title="sequence"); ax.grid(alpha=0.3, which="both")
    fig.savefig(os.path.join(a.out, "drift_vs_distance.png"), dpi=130, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (seq, (_, h)) in enumerate(sorted(curves.items())):
        ax.plot(np.array(h["dist"]) / 1000, h["dh"], label=seq, color=cmap(i), lw=1.2)
    ax.axhline(0, color="0.5", lw=0.8, ls="--")
    ax.set_xlabel("distance driven (km)"); ax.set_ylabel("estimated minus true camera height (m)")
    ax.set_title("Height error after the Sim(3) alignment")
    ax.legend(ncol=2, fontsize=8, title="sequence"); ax.grid(alpha=0.3)
    fig.savefig(os.path.join(a.out, "height_error.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
