"""Are differences between settings on the dev clip bigger than noise? Paired bootstrap over the clip.

  python kitti/benchmark/dev_noise.py --kitti ../kitti/dataset --runs outputs/bench/dev --ref off_rays_c16

For each run folder (poses.txt, or poses_refined.txt / poses_arrival.txt for streaming runs) the poses are aligned to
the ground truth (Sim(3), as in the scores), then resampled with the SAME random draws for every run:
  ATE      moving-block bootstrap over frames (blocks of 10 solved frames, ~4 s, keep the errors' autocorrelation)
  t_rel    bootstrap over the KITTI sub-segments (start every 10 frames, 100-800 m), per segment
A difference counts as real only if its 95 % interval excludes 0.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from run_kitti import align_sim3, read_kitti_poses  # noqa: E402


def segments(gt, step, lengths=(100, 200, 300, 400, 500, 600, 700, 800)):
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1))])
    out = []
    for first in range(0, len(gt), step):
        for L in lengths:
            last = int(np.searchsorted(d, d[first] + L, side="right"))
            if last < len(gt):
                out.append((first, last, L))
    return out


def seg_errors(pred, gt, segs):
    t, r = [], []
    for a, b, L in segs:
        e = np.linalg.inv(np.linalg.inv(pred[a]) @ pred[b]) @ (np.linalg.inv(gt[a]) @ gt[b])
        t.append(np.linalg.norm(e[:3, 3]) / L * 100)
        r.append(np.degrees(np.arccos(np.clip(0.5 * (np.trace(e[:3, :3]) - 1), -1, 1))) / L * 100)
    return np.array(t), np.array(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kitti", required=True)
    ap.add_argument("--seq", default="00")
    ap.add_argument("--runs", required=True, help="folder holding one sub-folder per run")
    ap.add_argument("--ref", required=True, help="run every other run is compared with")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--block", type=int, default=10)
    a = ap.parse_args()

    gt_all = read_kitti_poses(os.path.join(a.kitti, "poses", f"{a.seq}.txt"))
    runs = {}
    for d in sorted(glob.glob(os.path.join(a.runs, "*"))):
        if not os.path.isfile(os.path.join(d, "run.json")):
            continue
        name = os.path.basename(d)
        files = {"": "poses.txt"} if os.path.isfile(os.path.join(d, "poses.txt")) else \
            {"/refined": "poses_refined.txt", "/arrival": "poses_arrival.txt"}
        r = json.load(open(os.path.join(d, "run.json")))
        first, stride = r.get("first", r.get("start", 0)), r.get("stride", a.stride)
        for suffix, f in files.items():
            if os.path.isfile(os.path.join(d, f)):
                runs[name + suffix] = (read_kitti_poses(os.path.join(d, f)), first, stride)
    n_frames = {len(p) for p, _, _ in runs.values()}
    if len(n_frames) != 1:
        sys.exit(f"runs cover different numbers of frames: { {k: len(v[0]) for k, v in runs.items()} }")
    N = n_frames.pop()
    first, stride = next(iter(runs.values()))[1:]
    gt = gt_all[first:first + N * stride:stride]
    segs = segments(gt, step=max(1, 10 // stride))

    err2, tseg, rseg = {}, {}, {}
    for k, (p, _, _) in runs.items():
        al, _ = align_sim3(p, gt)
        err2[k] = ((al[:, :3, 3] - gt[:, :3, 3]) ** 2).sum(1)
        tseg[k], rseg[k] = seg_errors(al, gt, segs)

    rng = np.random.default_rng(0)
    nb = int(np.ceil(N / a.block))
    starts = rng.integers(0, N - a.block + 1, size=(a.n, nb))
    fidx = (starts[:, :, None] + np.arange(a.block)).reshape(a.n, -1)[:, :N]
    sidx = rng.integers(0, len(segs), size=(a.n, len(segs)))

    def boot(k):
        return np.sqrt(err2[k][fidx].mean(1)), tseg[k][sidx].mean(1), rseg[k][sidx].mean(1)

    ref = boot(a.ref)
    print(f"dev clip: {N} solved frames, {len(segs)} KITTI sub-segments, {a.n} paired bootstrap draws\n")
    print(f"{'run':24s} {'ATE m':>7s} {'95% CI':>15s} | {'t_rel %':>7s} {'95% CI':>13s} | {'r_rel':>6s} | "
          f"diff vs {a.ref}: ATE, t_rel, r_rel (95% CI; * = excludes 0)")
    rows = {}
    for k in runs:
        b = boot(k)
        ate, tr, rr = np.sqrt(err2[k].mean()), tseg[k].mean(), rseg[k].mean()
        ci = lambda x: np.percentile(x, [2.5, 97.5])
        d = [b[i] - ref[i] for i in range(3)]
        dci = [ci(x) for x in d]
        flag = ["*" if (lo > 0 or hi < 0) else " " for lo, hi in dci]
        rows[k] = dict(ate=ate, t_rel=tr, r_rel=rr, ate_ci=ci(b[0]).tolist(), t_rel_ci=ci(b[1]).tolist(),
                       diff_vs_ref={n: [float(x.mean()), *map(float, c)] for n, x, c in zip(("ate", "t_rel", "r_rel"), d, dci)})
        c0, c1 = ci(b[0]), ci(b[1])
        print(f"{k:24s} {ate:7.3f} [{c0[0]:5.2f},{c0[1]:5.2f}] | {tr:7.2f} [{c1[0]:4.2f},{c1[1]:4.2f}] | {rr:6.2f} | "
              + "  ".join(f"{d[i].mean():+.3f}[{dci[i][0]:+.2f},{dci[i][1]:+.2f}]{flag[i]}" for i in range(3)))
    json.dump(dict(ref=a.ref, frames=N, segments=len(segs), draws=a.n, block=a.block, runs=rows),
              open(os.path.join(a.runs, f"dev_noise_ref_{a.ref.replace('/', '_')}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
