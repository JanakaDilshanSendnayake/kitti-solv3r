"""Make a browser viewer (.html) from a saved Solv3R point cloud (.ply), with the camera path from the matching .npz.

  python kitti/extras/ply_to_html.py out/offline_s2_c32/solve.ply            # writes out/offline_s2_c32/solve.html
  python kitti/extras/ply_to_html.py out/offline_s2_c32/solve.ply --points 2000000

Uses the repo's solv3r.export.write_html (three.js is loaded from a CDN when the page opens, about 1 MB).
"""
import argparse
import os

import numpy as np

from solv3r.export import write_html


def read_ply(path):
    with open(path, "rb") as f:
        header = []
        while (line := f.readline().decode().strip()) != "end_header":
            header.append(line)
        n = int(next(h for h in header if h.startswith("element vertex")).split()[-1])
        types = {"float": "<f4", "double": "<f8", "uchar": "u1"}
        dt = np.dtype([(p[2], types[p[1]]) for p in (h.split() for h in header if h.startswith("property"))])
        v = np.frombuffer(f.read(n * dt.itemsize), dtype=dt)
    return np.stack([v["x"], v["y"], v["z"]], 1), np.stack([v["red"], v["green"], v["blue"]], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply")
    ap.add_argument("--out", help="default: the .ply path with .html")
    ap.add_argument("--points", type=int, default=1_000_000, help="points kept in the page (random subsample)")
    a = ap.parse_args()
    xyz, rgb = read_ply(a.ply)
    npz = os.path.splitext(a.ply)[0] + ".npz"
    c2w = np.load(npz)["c2w"].astype(np.float64) if os.path.isfile(npz) else None
    out = a.out or os.path.splitext(a.ply)[0] + ".html"
    title = os.path.basename(os.path.dirname(os.path.abspath(a.ply)))
    write_html(out, xyz, rgb, c2w, max_points=a.points, title=title)
    print(f"{out}: {min(len(xyz), a.points):,} of {len(xyz):,} points, "
          f"{0 if c2w is None else len(c2w)} cameras, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
