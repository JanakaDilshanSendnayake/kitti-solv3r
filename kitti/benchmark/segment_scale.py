"""Scale drift of offline vs streaming, measured the same way (step 2b's cross-check). GT for analysis only.

  python kitti/benchmark/segment_scale.py --kitti ../kitti/dataset --offline outputs/bench/offline \
      --stream outputs/bench/stream --out outputs/bench/segment_scale

Each estimated trajectory (offline: joined poses.txt; streaming: poses_refined.txt) is cut into consecutive,
non-overlapping segments of --seg solved frames. Each segment is fitted to its ground truth with a Sim(3); its scale
sigma_j is metres per map unit. Drift D_j = sigma_1 / sigma_j (1 = same scale as the start; 0.5 = the map is half size
there). Segments where the ground truth moves less than --min-move m are skipped (scale undefined).
Streaming has no window joins, so if it drifts as much as offline, the drift comes from the model, not the joins.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from run_kitti import read_kitti_poses, umeyama  # noqa: E402


def segment_drift(est, gt, seg, min_move):
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1))])
    out = []
    for a in range(0, len(est) - seg + 1, seg):
        g = gt[a:a + seg, :3, 3]
        if np.linalg.norm(g[-1] - g[0]) < min_move:
            continue
        s, _, _ = umeyama(est[a:a + seg, :3, 3], g)
        out.append(dict(start=a, dist_m=float(dist[a + seg // 2]), sigma=float(s)))
    for x in out:
        x["D"] = out[0]["sigma"] / x["sigma"]
    return out


def ids_of(run_dir, n):
    r = json.load(open(os.path.join(run_dir, "run.json")))
    if os.path.isfile(os.path.join(run_dir, "windows.npz")):
        return np.load(os.path.join(run_dir, "windows.npz"))["ids"]
    first, stride = r.get("first", r.get("start", 0)), r.get("stride", 2)
    return np.arange(first, first + n * stride, stride)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kitti", required=True)
    ap.add_argument("--offline", required=True)
    ap.add_argument("--stream", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seg", type=int, default=32)
    ap.add_argument("--min-move", type=float, default=5.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    res = {}
    for d in sorted(glob.glob(os.path.join(a.offline, "seq*"))):
        seq = os.path.basename(d)[3:]
        sd = os.path.join(a.stream, f"seq{seq}")
        if not os.path.isfile(os.path.join(sd, "poses_refined.txt")):
            continue
        gt_all = read_kitti_poses(os.path.join(a.kitti, "poses", f"{seq}.txt"))
        off = read_kitti_poses(os.path.join(d, "poses.txt"))
        st = read_kitti_poses(os.path.join(sd, "poses_refined.txt"))
        ido, ids_ = ids_of(d, len(off)), ids_of(sd, len(st))
        if len(ido) != len(ids_) or (np.asarray(ido) != np.asarray(ids_)).any():
            print(f"seq {seq}: offline and streaming frames differ ({len(ido)} vs {len(ids_)}); skipped")
            continue
        gt = gt_all[ido]
        ro, rs = segment_drift(off, gt, a.seg, a.min_move), segment_drift(st, gt, a.seg, a.min_move)
        lo, ls = np.log([x["D"] for x in ro]), np.log([x["D"] for x in rs])
        res[seq] = dict(segments=len(ro), offline=ro, stream=rs,
                        offline_D_end=float(ro[-1]["D"]), stream_D_end=float(rs[-1]["D"]),
                        offline_abs_log_D_mean=float(np.abs(lo).mean()), stream_abs_log_D_mean=float(np.abs(ls).mean()),
                        offline_seg_log_sd=float(np.std(np.diff(lo))), stream_seg_log_sd=float(np.std(np.diff(ls))))
        r = res[seq]
        print(f"seq {seq}: {r['segments']:3d} segments | D at end: offline {r['offline_D_end']:.2f}, streaming "
              f"{r['stream_D_end']:.2f} | mean |ln D|: offline {r['offline_abs_log_D_mean']:.3f}, streaming "
              f"{r['stream_abs_log_D_mean']:.3f} | segment-to-segment sd of ln scale: offline "
              f"{r['offline_seg_log_sd']:.3f}, streaming {r['stream_seg_log_sd']:.3f}")
    json.dump(dict(seg=a.seg, min_move=a.min_move, results=res), open(os.path.join(a.out, "segment_scale.json"), "w"),
              indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seqs = sorted(res)
    cols = 4
    rows = int(np.ceil(len(seqs) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows), squeeze=False)
    for ax, seq in zip(axs.flat, seqs):
        r = res[seq]
        ax.plot([x["dist_m"] / 1000 for x in r["offline"]], [x["D"] for x in r["offline"]], label="offline (windows)",
                color="#1f77b4", lw=1.6)
        ax.plot([x["dist_m"] / 1000 for x in r["stream"]], [x["D"] for x in r["stream"]], label="streaming L8 (refined)",
                color="#ff7f0e", lw=1.2)
        ax.axhline(1, color="0.5", lw=0.8, ls="--")
        ax.set_yscale("log"); ax.set_title(f"seq {seq}"); ax.grid(alpha=0.3, which="both")
        ax.set_xlabel("km"); ax.set_ylabel("scale drift D")
    for ax in list(axs.flat)[len(seqs):]:
        ax.axis("off")
    axs.flat[0].legend(fontsize=8)
    fig.suptitle(f"Scale drift measured on {a.seg}-frame segments (1 = scale at the start)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "segment_scale.png"), dpi=120)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
