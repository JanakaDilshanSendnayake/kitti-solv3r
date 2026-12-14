"""Build an interactive drive-through viewer (one self-contained .html) from a Solv3R result.

Works with the offline result (out/.../solve.npz from offline_kitti.py --ply) and the streaming one
(out/.../stream.npz from reconstruct.py). Every point remembers which frame it came from, so the viewer can build the
map as you drive. With KITTI ground truth the scene is aligned to it (Sim(3)), so distances and speeds are in metres.

  python make_viewer.py out/offline_s2_c32/solve.npz --frames kitti/dataset/sequences/00/image_2
  python make_viewer.py out/recon_s4/stream.npz      --frames kitti/dataset/sequences/00/image_2 --points 1500000

Writes <npz folder>/viewer.html (open it in Chrome / Edge / Firefox; three.js loads from a CDN, ~1 MB, once).
"""
import argparse
import base64
import io
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from offline_windowed import sim3_from_cameras  # noqa: E402
from run_kitti import read_kitti_poses  # noqa: E402
from solv3r import load_images  # noqa: E402
from solv3r.viewer.pack import depth_edges  # noqa: E402

TEMPLATE = os.path.join(HERE, "viewer", "drive_viewer.html")
FLIP = np.diag([1.0, -1.0, -1.0])           # KITTI / OpenCV camera axes (x right, y down, z ahead) -> three.js (y up)


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def thumb(path, width):
    im = Image.open(path).convert("RGB")
    im = im.resize((width, max(1, round(im.height * width / im.width))), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=72)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", help="solve.npz (offline) or stream.npz (streaming)")
    ap.add_argument("--frames", required=True, help="folder with the frames the npz names, e.g. kitti/dataset/sequences/00/image_2")
    ap.add_argument("--gt", default="auto", help="KITTI pose file (auto: <kitti>/poses/<seq>.txt next to --frames; 'none': skip)")
    ap.add_argument("--out", help="default: viewer.html next to the npz")
    ap.add_argument("--points", type=int, default=2_000_000, help="points in the page (spread evenly over the frames)")
    ap.add_argument("--frame-keep", type=float, default=0.85, help="most confident share of each frame's pixels kept")
    ap.add_argument("--max-dist", type=float, default=60.0, help="drop points farther than this from their camera (m)")
    ap.add_argument("--thumb-width", type=int, default=480, help="width of the camera images shown while driving")
    ap.add_argument("--title", default=None)
    a = ap.parse_args()

    d = np.load(a.npz)
    c2w = (d["c2w_exit"] if "c2w_exit" in d.files else d["c2w"]).astype(np.float64)   # stream: pose after refinement
    K = d["K"].astype(np.float64)
    depth = d["depth"].astype(np.float32)
    conf = d["depth_conf"].astype(np.float32)
    names = [str(n) for n in d["names"]]
    T, H, W = depth.shape
    paths = [os.path.join(a.frames, n) for n in names]
    ids = [int(os.path.splitext(n)[0]) for n in names]
    seq_dir = os.path.dirname(os.path.normpath(a.frames))
    seq = os.path.basename(seq_dir)

    # -- scale and frame: align to the ground truth when there is one (metres), else guess ~36 km/h
    times_path = os.path.join(seq_dir, "times.txt")
    times = np.loadtxt(times_path)[ids] if os.path.isfile(times_path) else np.array(ids) * 0.1
    gt_path = (os.path.join(os.path.dirname(os.path.dirname(seq_dir)), "poses", f"{seq}.txt") if a.gt == "auto"
               else None if a.gt == "none" else a.gt)
    gt_all = read_kitti_poses(gt_path) if gt_path and os.path.isfile(gt_path) else None
    if gt_all is not None:
        s, R, t = sim3_from_cameras(c2w, gt_all[ids])   # rotations too: position-only fits roll on straight roads
        metric = True
    else:
        step = np.median(np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1))
        s, R, t, metric = float(10.0 * np.median(np.diff(times)) / max(step, 1e-9)), np.eye(3), np.zeros(3), False
    print(f"{T} frames {ids[0]}-{ids[-1]} | scale {s:.3f} ({'from ground truth' if metric else 'guessed, no ground truth'})")

    def world(X):                                       # model frame -> aligned metres -> three.js axes
        return (s * X @ R.T + t) @ FLIP.T

    cam_pos = world(c2w[:, :3, 3])
    cam_rot = FLIP @ (R @ c2w[:, :3, :3]) @ FLIP        # three.js camera looks along its -z, y up
    quat = Rotation.from_matrix(cam_rot).as_quat()      # x, y, z, w (three.js order)

    # -- points: every frame's depth, no depth edges, its most confident share, near enough; remember the frame
    images = load_images(paths, (H, W))
    rgb = (images.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()
    edges = depth_edges(torch.from_numpy(depth)).numpy()
    budget = max(1, a.points // T)
    rng = np.random.default_rng(0)
    P, C, F = [], [], []
    for f in range(T):
        z, c = depth[f], conf[f]
        ok = np.isfinite(z) & (z > 0) & ~edges[f] & (z * s < a.max_dist)
        if not ok.any():
            continue
        ok &= c >= np.quantile(c[ok], 1 - a.frame_keep)
        ys, xs = np.nonzero(ok)
        if len(ys) > budget:
            sel = rng.choice(len(ys), budget, replace=False)
            ys, xs = ys[sel], xs[sel]
        zz = z[ys, xs]
        Xc = np.stack([(xs + 0.5 - K[f, 0, 2]) / K[f, 0, 0] * zz, (ys + 0.5 - K[f, 1, 2]) / K[f, 1, 1] * zz, zz], 1)
        P.append(world(Xc @ c2w[f, :3, :3].T + c2w[f, :3, 3]))
        C.append(rgb[f, ys, xs])
        F.append(np.full(len(ys), f, np.uint16))
    P, C, F = np.concatenate(P), np.concatenate(C), np.concatenate(F)
    lo, hi = P.min(0), P.max(0)
    Q = np.round((P - lo) / np.maximum(hi - lo, 1e-9) * 65535).astype("<u2")
    print(f"{len(P):,} points, box {np.round(hi - lo, 1)} m")

    # -- ground-truth path (every frame between the first and last, for a smooth line), scores of the run
    gt_line = None
    if gt_all is not None:
        gt_line = (gt_all[ids[0]:ids[-1] + 1, :3, 3] @ FLIP.T).round(3).tolist()
    scores = None
    run_json = os.path.join(os.path.dirname(os.path.abspath(a.npz)), "run.json")
    if os.path.isfile(run_json):
        r = json.load(open(run_json))
        scores = r.get("scores") or r.get("scores_refined")

    thumbs_every = max(1, -(-T // 400))
    thumbs = [thumb(paths[i], a.thumb_width) for i in range(0, T, thumbs_every)]
    kind = "streaming" if "c2w_exit" in d.files else "offline"
    title = a.title or f"KITTI {seq} · Solv3R {kind}"
    data = dict(
        title=title, seq=seq, kind=kind, metric=metric, scale=s, source=os.path.relpath(a.npz, HERE),
        frames=dict(n=T, ids=ids, times=np.round(times - times[0], 4).tolist(), pos=cam_pos.round(4).tolist(),
                    quat=quat.round(6).tolist(), fx=float(np.median(K[:, 0, 0])), fy=float(np.median(K[:, 1, 1])),
                    w=W, h=H),
        gt=gt_line, scores=scores,
        points=dict(n=len(P), lo=lo.tolist(), hi=hi.tolist(), q=b64(Q), rgb=b64(C), frame=b64(F)),
        thumbs=dict(every=thumbs_every, jpg=thumbs),
    )
    page = open(TEMPLATE, encoding="utf-8").read()
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = page.replace("__TITLE__", title.replace("<", "&lt;")).replace("__DATA__", blob)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.npz)), "viewer.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(page)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
