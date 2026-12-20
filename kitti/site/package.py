"""Package one sequence's Solv3R result for the hosted viewer: <site>/data/<seq>/ and <site>/data/sequences.json.

  python kitti/site/package.py out/seq00/solve.npz --frames kitti/dataset/sequences/00/image_2 --site ../kitti-solv3r

Input: solve.npz from offline.py (or offline_clip.py --ply; stream.npz from reconstruct.py also works), and
the frames it names. With KITTI ground truth the scene is aligned to it (Sim(3)), so the viewer shows metres.

Output, per sequence:
  meta.json        cameras (position, quaternion), times, frame numbers, ground-truth path, scores, chunk table
  overview.bin     a light sample of the whole route (first view, orbit and top views)
  chunks/cNNN.bin  the full-density points, --chunk-frames solved frames per file
  frames/NNNNNN.jpg  the camera image of each solved frame
Point files: n x 3 uint16 positions (quantised to the file's box, in meta), then n x 3 uint8 colours. Little-endian,
no header. The points are grouped by frame; meta gives each file's runs [[frame, count], ...] (frame = index into the
sequence's solved frames).
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import read_kitti_poses, sim3_from_cameras  # noqa: E402
from solv3r import load_images  # noqa: E402
from solv3r.viewer.pack import depth_edges  # noqa: E402

FLIP = np.diag([1.0, -1.0, -1.0])           # KITTI / OpenCV camera axes (x right, y down, z ahead) -> three.js (y up)


_SKY = {}


def find_sky_model(path):
    """The sky model to use: --sky-model if given, else skyseg.onnx in kitti/, in the repository root or the working
    directory, whichever exists (the network is 176 MB: never download a second copy)."""
    if path:
        return path
    kitti = os.path.dirname(HERE)
    for c in (os.path.join(kitti, "skyseg.onnx"), os.path.join(os.path.dirname(kitti), "skyseg.onnx"), "skyseg.onnx"):
        if os.path.isfile(c):
            return c
    return os.path.join(kitti, "skyseg.onnx")            # not found anywhere: downloaded to kitti/ on first use


def sky_masks(images, grow, model):
    """(S, H, W) bool, True on sky: Solv3R's sky segmentation (an ONNX network from the DVLT demo; 176 MB, downloaded
    once), loaded once, the mask grown by `grow` pixels to take the band along the horizon too."""
    import cv2
    from solv3r.network import skyseg
    if "session" not in _SKY:
        skyseg.SKYSEG_ONNX_PATH = model
        if not os.path.isfile(model):
            print(f"[sky] downloading the sky segmentation model (176 MB) to {model}")
        _SKY["session"] = skyseg._load_session()
        skyseg._load_session = lambda *a, **k: _SKY["session"]       # the repo reloads the model on every call
    m = skyseg.segment_sky(images.float().clamp(0, 1))
    if grow:
        k = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
        m = np.stack([cv2.dilate(x.astype(np.uint8), k) > 0 for x in m])
    return m


def save_thumb(src, dst, width):
    im = Image.open(src).convert("RGB")
    im.resize((width, max(1, round(im.height * width / im.width))), Image.BILINEAR).save(dst, "JPEG", quality=72)


def write_points(path, P, C, F):
    """Positions and colours to the file; the frame of each point goes to meta as runs [[frame, count], ...] (the
    points are written frame by frame, so a per-point frame index would be 2 bytes of every 11 spent on nothing)."""
    F = np.asarray(F)
    assert (np.diff(F.astype(np.int64)) >= 0).all(), "points must be grouped by frame"
    lo, hi = P.min(0), P.max(0)
    Q = np.round((P - lo) / np.maximum(hi - lo, 1e-9) * 65535).astype("<u2")
    with open(path, "wb") as f:
        f.write(Q.tobytes())
        f.write(np.ascontiguousarray(C, np.uint8).tobytes())
    fr, cnt = np.unique(F, return_counts=True)
    return dict(n=int(len(P)), lo=lo.round(3).tolist(), hi=hi.round(3).tolist(), bytes=os.path.getsize(path),
                runs=[[int(a), int(b)] for a, b in zip(fr, cnt)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz")
    ap.add_argument("--frames", required=True, help="folder with the frames the npz names")
    ap.add_argument("--site", required=True, help="the site repo (gets data/<seq>/)")
    ap.add_argument("--seq", default=None, help="sequence id (default: the folder above --frames)")
    ap.add_argument("--gt", default="auto", help="KITTI pose file (auto: <kitti>/poses/<seq>.txt; 'none': skip)")
    ap.add_argument("--points-per-frame", type=int, default=13300, help="points kept per solved frame")
    ap.add_argument("--chunk-frames", type=int, default=50, help="solved frames per chunk file")
    ap.add_argument("--overview", type=int, default=300_000, help="points in overview.bin")
    ap.add_argument("--frame-keep", type=float, default=0.85, help="most confident share of each frame's pixels kept")
    ap.add_argument("--max-dist", type=float, default=60.0, help="drop points farther than this from their camera (m)")
    ap.add_argument("--sky-mask", action="store_true", help="leave the sky out with a sky segmentation network "
                    "(176 MB download on first use; removes the sky-coloured fringe along roofs and treetops)")
    ap.add_argument("--sky-grow", type=int, default=2, help="with --sky-mask: grow the sky mask by this many pixels")
    ap.add_argument("--sky-model", default=None, help="with --sky-mask: path of skyseg.onnx (default: in kitti/, "
                    "the repository root or the working directory; downloaded only if none exists)")
    ap.add_argument("--in-car-view", choices=("nearby", "whole"), default=None,
                    help="what the viewer shows while in the car: 'nearby' frames only (for routes that revisit "
                         "streets, which appear doubled without loop closure) or the 'whole' map (default; kept from "
                         "the existing sequence list when not given)")
    ap.add_argument("--thumb-width", type=int, default=480)
    ap.add_argument("--title", default=None)
    a = ap.parse_args()

    d = np.load(a.npz)
    c2w = (d["c2w_exit"] if "c2w_exit" in d.files else d["c2w"]).astype(np.float64)
    K = d["K"].astype(np.float64)
    depth, conf = d["depth"], d["depth_conf"]
    names = [str(n) for n in d["names"]]
    T, H, W = depth.shape
    paths = [os.path.join(a.frames, n) for n in names]
    ids = [int(os.path.splitext(n)[0]) for n in names]
    seq_dir = os.path.dirname(os.path.normpath(a.frames))
    seq = a.seq or os.path.basename(seq_dir)
    final = os.path.join(a.site, "data", seq)
    out = final + ".building"                      # built aside and swapped in at the end: the site never breaks
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "chunks"))
    os.makedirs(os.path.join(out, "frames"))

    times_path = os.path.join(seq_dir, "times.txt")
    times = np.loadtxt(times_path)[ids] if os.path.isfile(times_path) else np.array(ids) * 0.1
    gt_path = (os.path.join(os.path.dirname(os.path.dirname(seq_dir)), "poses", f"{seq}.txt") if a.gt == "auto"
               else None if a.gt == "none" else a.gt)
    gt_all = read_kitti_poses(gt_path) if gt_path and os.path.isfile(gt_path) else None
    if gt_all is not None:
        # rotations averaged over all cameras, then scale and shift from the centres: a position-only fit (umeyama)
        # leaves the roll about the road undetermined on straight sequences and tilts the whole scene
        s, R, t = sim3_from_cameras(c2w, gt_all[ids])
        metric = True
    else:
        step = np.median(np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1))
        s, R, t, metric = float(10.0 * np.median(np.diff(times)) / max(step, 1e-9)), np.eye(3), np.zeros(3), False

    def world(X):
        return (s * X @ R.T + t) @ FLIP.T

    cam_pos = world(c2w[:, :3, 3])
    quat = Rotation.from_matrix(FLIP @ (R @ c2w[:, :3, :3]) @ FLIP).as_quat()
    km = float(np.linalg.norm(np.diff(cam_pos, axis=0), axis=1).sum() / 1000)
    print(f"seq {seq}: {T} frames {ids[0]}-{ids[-1]}, {km:.2f} km | scale {s:.3f} "
          f"({'ground truth' if metric else 'guessed'})")

    sky_model = find_sky_model(a.sky_model) if a.sky_mask else None
    if sky_model:
        print(f"sky mask: {sky_model}" + ("" if os.path.isfile(sky_model) else " (will be downloaded, 176 MB)"))
    rng = np.random.default_rng(0)
    ov_per_frame = max(1, a.overview // T)
    chunks, ov = [], ([], [], [])
    v_all, u_all = np.mgrid[0:H, 0:W]
    for c0 in range(0, T, a.chunk_frames):
        c1 = min(T, c0 + a.chunk_frames)
        imgs = load_images(paths[c0:c1], (H, W))
        rgb = (imgs.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()
        dch = depth[c0:c1].astype(np.float32)
        edges = depth_edges(torch.from_numpy(dch)).numpy()
        if a.sky_mask:
            edges |= sky_masks(imgs, a.sky_grow, sky_model)
        P, C, F = [], [], []
        for j, f in enumerate(range(c0, c1)):
            z, c = dch[j], conf[f].astype(np.float32)
            ok = np.isfinite(z) & (z > 0) & ~edges[j] & (z * s < a.max_dist)
            if not ok.any():
                continue
            ok &= c >= np.quantile(c[ok], 1 - a.frame_keep)
            ys, xs = np.nonzero(ok)
            if len(ys) > a.points_per_frame:
                sel = rng.choice(len(ys), a.points_per_frame, replace=False)
                ys, xs = ys[sel], xs[sel]
            zz = z[ys, xs]
            Xc = np.stack([(xs + 0.5 - K[f, 0, 2]) / K[f, 0, 0] * zz, (ys + 0.5 - K[f, 1, 2]) / K[f, 1, 1] * zz, zz], 1)
            Xw = world(Xc @ c2w[f, :3, :3].T + c2w[f, :3, 3])
            P.append(Xw); C.append(rgb[j, ys, xs]); F.append(np.full(len(ys), f, np.uint16))
            o = rng.choice(len(ys), min(len(ys), ov_per_frame), replace=False)
            ov[0].append(Xw[o]); ov[1].append(rgb[j, ys[o], xs[o]]); ov[2].append(F[-1][o])
            save_thumb(paths[f], os.path.join(out, "frames", f"{ids[f]:06d}.jpg"), a.thumb_width)
        if not P:
            continue
        name = f"c{len(chunks):03d}.bin"
        info = write_points(os.path.join(out, "chunks", name), np.concatenate(P), np.concatenate(C), np.concatenate(F))
        chunks.append(dict(file=name, f0=c0, f1=c1 - 1, **info))
        print(f"  {name}: frames {ids[c0]}-{ids[c1 - 1]}, {info['n']:,} points, {info['bytes'] / 1e6:.1f} MB")
    ov_info = write_points(os.path.join(out, "overview.bin"), *(np.concatenate(x) for x in ov))

    scores = None
    run_json = os.path.join(os.path.dirname(os.path.abspath(a.npz)), "run.json")
    if os.path.isfile(run_json):
        r = json.load(open(run_json))
        scores = r.get("scores") or r.get("scores_refined")
    total_pts = sum(c["n"] for c in chunks)
    gt_line = (gt_all[ids[0]:ids[-1] + 1, :3, 3] @ FLIP.T).round(2).tolist() if gt_all is not None else None
    meta = dict(
        seq=seq, title=a.title or f"KITTI {seq}", metric=metric, scale=round(s, 5), km=round(km, 3),
        frames=dict(n=T, ids=ids, times=np.round(times - times[0], 3).tolist(), pos=cam_pos.round(3).tolist(),
                    quat=quat.round(5).tolist(), fx=float(np.median(K[:, 0, 0])), fy=float(np.median(K[:, 1, 1])),
                    w=W, h=H),
        gt=gt_line, scores=scores, points=total_pts, sky_mask=bool(a.sky_mask), overview=dict(file="overview.bin", **ov_info), chunks=chunks)
    with open(os.path.join(out, "meta.json"), "w") as fh:
        json.dump(meta, fh, separators=(",", ":"))

    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(out) for f in fs)
    if os.path.isdir(final):
        shutil.rmtree(final)
    os.replace(out, final)
    out = final
    index_path = os.path.join(a.site, "data", "sequences.json")
    index = json.load(open(index_path)) if os.path.isfile(index_path) else []
    old = next((e for e in index if e["seq"] == seq), {})
    view = a.in_car_view or old.get("in_car_view")      # kept across re-packaging unless set again
    index = [e for e in index if e["seq"] != seq] + [dict(
        **({"in_car_view": view} if view and view != "whole" else {}),
        seq=seq, title=meta["title"], frames=T, raw_frames=ids[-1] - ids[0] + 1, km=round(km, 2), points=total_pts,
        mb=round(size / 1e6, 1), scores=scores, preview=f"data/{seq}/frames/{ids[min(T - 1, T // 3)]:06d}.jpg")]
    index.sort(key=lambda e: e["seq"])
    with open(index_path, "w") as fh:
        json.dump(index, fh, indent=1)
    print(f"seq {seq}: {total_pts:,} points in {len(chunks)} chunks, overview {ov_info['n']:,} | {size / 1e6:.1f} MB "
          f"-> {out}")


if __name__ == "__main__":
    main()
