"""Solv3R depth against KITTI Velodyne, on every n-th frame of each benchmarked sequence.

  python kitti/benchmark/depth_lidar.py --runs outputs/bench/offline --images ../kitti/dataset \
      --lidar "C:/Users/janak/OneDrive/Documents/GitHub/dataset" --every 10 --out outputs/bench/depth

Ground truth: the frame's Velodyne scan projected into the left colour camera with the sequence's calib.txt:
X_cam0 = Tr . X_velo, [u v w] = P2 . X_cam0, depth = w (z-depth, as Solv3R's: checked by check_depth_convention.py);
points inside the image with 0 < depth <= --max-depth; where several land on one pixel the nearest is kept.
Prediction: the depth in solve.npz (model resolution, already in the joined map's units), resized bilinearly to the
original image (the model input is the whole frame resized, no crop) and read at the LiDAR pixels. No confidence
filtering: every LiDAR pixel counts.

Two scorings, both averaged per frame then over frames:
  A  per-frame median scaling, pred * median(gt) / median(pred): the standard monocular protocol (shape only)
  B  one scale per sequence: pred * the Sim(3) scale of the pose alignment (run.json scores.sim3_scale); no depth
     ground truth sets the scale, so this includes the map's scale drift
Metrics: AbsRel, RMSE (m), delta < 1.25.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def read_calib(path):
    c = {}
    for line in open(path):
        if ":" in line:
            k, v = line.split(":", 1)
            c[k.strip()] = np.array([float(x) for x in v.split()])
    P2 = c["P2"].reshape(3, 4)
    Tr = np.vstack([c["Tr"].reshape(3, 4), [0, 0, 0, 1]])
    return P2, Tr


def lidar_depth(scan_path, P2, Tr, H, W, max_depth):
    pts = np.fromfile(scan_path, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    cam = (Tr @ np.c_[pts, np.ones(len(pts))].T)                    # 4 x N, camera 0
    uvw = P2 @ cam                                                     # 3 x N, left colour camera
    z = uvw[2]
    ok = (z > 0) & (z <= max_depth)
    u = np.round(uvw[0, ok] / z[ok]).astype(int)
    v = np.round(uvw[1, ok] / z[ok]).astype(int)
    z = z[ok]
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z = u[inside], v[inside], z[inside]
    order = np.argsort(-z)                                             # far first, so the nearest is written last
    D = np.zeros((H, W))
    D[v[order], u[order]] = z[order]
    return D


def metrics(p, g):
    r = np.maximum(p / g, g / p)
    return dict(abs_rel=float(np.mean(np.abs(p - g) / g)), rmse=float(np.sqrt(np.mean((p - g) ** 2))),
                d1=float(np.mean(r < 1.25)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="folder with seqXX sub-folders holding solve.npz and run.json")
    ap.add_argument("--images", required=True, help="KITTI root of the colour frames (for the original image size)")
    ap.add_argument("--lidar", required=True, help="KITTI root holding sequences/XX/velodyne and calib.txt")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--max-depth", type=float, default=80.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    results = {}
    for d in sorted(glob.glob(os.path.join(a.runs, "seq*"))):
        if not os.path.isfile(os.path.join(d, "solve.npz")):
            continue
        run = json.load(open(os.path.join(d, "run.json")))
        seq, scale = run["seq"], run["scores"]["sim3_scale"]
        npz = np.load(os.path.join(d, "solve.npz"))
        names = [str(n) for n in npz["names"]]
        ids = [int(os.path.splitext(n)[0]) for n in names]
        P2, Tr = read_calib(os.path.join(a.lidar, "sequences", seq, "calib.txt"))
        W, H = Image.open(os.path.join(a.images, "sequences", seq, "image_2", names[0])).size
        A, B, npts = [], [], []
        for i, f in enumerate(ids):
            if f % a.every:
                continue
            scan = os.path.join(a.lidar, "sequences", seq, "velodyne", f"{f:06d}.bin")
            if not os.path.isfile(scan):
                continue
            gt = lidar_depth(scan, P2, Tr, H, W, a.max_depth)
            m = gt > 0
            pred = F.interpolate(torch.from_numpy(npz["depth"][i].astype(np.float32))[None, None], size=(H, W),
                                 mode="bilinear", align_corners=False)[0, 0].numpy().astype(np.float64)
            p, g = np.maximum(pred[m], 1e-6), gt[m]
            A.append(metrics(p * np.median(g) / np.median(p), g))
            B.append(metrics(p * scale, g))
            npts.append(int(m.sum()))
        mean = lambda L: {k: float(np.mean([x[k] for x in L])) for k in L[0]}
        results[seq] = dict(frames=len(A), lidar_px_per_frame=float(np.mean(npts)), image=[H, W], sim3_scale=scale,
                            A=mean(A), B=mean(B))
        r = results[seq]
        print(f"seq {seq}: {r['frames']:4d} frames, {r['lidar_px_per_frame']:6.0f} LiDAR px/frame | "
              f"A AbsRel {r['A']['abs_rel']:.3f} RMSE {r['A']['rmse']:5.2f} d1 {r['A']['d1']:.3f} | "
              f"B AbsRel {r['B']['abs_rel']:.3f} RMSE {r['B']['rmse']:5.2f} d1 {r['B']['d1']:.3f}")
    allA = [results[s]["A"] for s in results]
    allB = [results[s]["B"] for s in results]
    nf = np.array([results[s]["frames"] for s in results])
    wmean = lambda L, k: float(np.sum([x[k] * n for x, n in zip(L, nf)]) / nf.sum())
    results["_all_frames"] = dict(frames=int(nf.sum()), A={k: wmean(allA, k) for k in allA[0]},
                                  B={k: wmean(allB, k) for k in allB[0]})
    o = results["_all_frames"]
    print(f"all {o['frames']} frames: A AbsRel {o['A']['abs_rel']:.3f} RMSE {o['A']['rmse']:.2f} d1 {o['A']['d1']:.3f} | "
          f"B AbsRel {o['B']['abs_rel']:.3f} RMSE {o['B']['rmse']:.2f} d1 {o['B']['d1']:.3f}")
    json.dump(dict(settings=vars(a), results=results), open(os.path.join(a.out, "depth.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
