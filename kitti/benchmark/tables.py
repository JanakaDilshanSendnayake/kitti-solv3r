"""Benchmark tables (markdown) from the run folders: main pose table and offline vs streaming.

  python kitti/benchmark/tables.py --kitti ../kitti/dataset --offline outputs/bench/offline --stream outputs/bench/stream \
      --out outputs/bench/tables.md
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from run_kitti import read_kitti_poses  # noqa: E402

LOOPS = {"00": "yes", "01": "no", "02": "yes", "03": "no", "04": "no", "05": "yes", "06": "yes", "07": "yes",
         "08": "yes", "09": "yes", "10": "no"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kitti", required=True)
    ap.add_argument("--offline", required=True)
    ap.add_argument("--stream", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    off, st = {}, {}
    for d in sorted(glob.glob(os.path.join(a.offline, "seq*"))):
        if os.path.isfile(os.path.join(d, "run.json")):
            off[os.path.basename(d)[3:]] = json.load(open(os.path.join(d, "run.json")))
    for d in sorted(glob.glob(os.path.join(a.stream, "seq*"))):
        r = json.load(open(os.path.join(d, "run.json"))) if os.path.isfile(os.path.join(d, "run.json")) else None
        if r and r.get("finished"):
            st[os.path.basename(d)[3:]] = r

    L = ["## Pose, offline (frozen protocol)", "",
         "| Seq | Length (km) | Loops? | Frames solved | ATE (m) | t_rel (%) | r_rel (°/100 m) | Time (s) |",
         "|---|---|---|---|---|---|---|---|"]
    agg = []
    for s, r in off.items():
        gt = read_kitti_poses(os.path.join(a.kitti, "poses", f"{s}.txt"))
        km = np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1).sum() / 1000
        sc = r["scores"]
        agg.append((km, sc["ate_m"], sc["t_rel_percent"], sc["r_rel_deg_per_100m"], r["seconds"], r["frames"]))
        L.append(f"| {s}{'*' if s == '00' else ''} | {km:.2f} | {LOOPS[s]} | {r['frames']} | {sc['ate_m']:.2f} | "
                 f"{sc['t_rel_percent']:.2f} | {sc['r_rel_deg_per_100m']:.2f} | {r['seconds']:.0f} |")
    A = np.array(agg)
    L.append(f"| **Mean ({len(A)} seq)** | {A[:, 0].sum():.2f} total | | {int(A[:, 5].sum())} | {A[:, 1].mean():.2f} | "
             f"{A[:, 2].mean():.2f} | {A[:, 3].mean():.2f} | {A[:, 4].sum():.0f} total |")
    L += ["", "\\* first 300 frames (150 solved) were the dev clip used to choose the settings.", ""]

    L += ["## Offline vs streaming (same frames, camera-head poses)", "",
          "| Mode | Sees | ATE (m) | t_rel (%) | r_rel (°/100 m) | ms / frame |", "|---|---|---|---|---|---|"]
    common = [s for s in off if s in st]
    def mean(rows, key):
        return float(np.mean([x[key] for x in rows]))
    o = [off[s]["scores"] for s in common]
    ms_off = np.sum([off[s]["seconds"] for s in common]) * 1000 / np.sum([off[s]["frames"] for s in common])
    L.append(f"| Offline windows | past + future in its window | {mean(o, 'ate_m'):.2f} | {mean(o, 't_rel_percent'):.2f} | "
             f"{mean(o, 'r_rel_deg_per_100m'):.2f} | {ms_off:.0f} |")
    ms_st = np.sum([st[s]["wall_s"] for s in common]) * 1000 / np.sum([st[s]["frames_done"] for s in common])
    for key, name, sees in (("scores_refined", "Streaming L8, refined", "past + a little future"),
                            ("scores_arrival", "Streaming L8, on arrival", "past only (real time)")):
        x = [st[s][key] for s in common]
        L.append(f"| {name} | {sees} | {mean(x, 'ate_m'):.2f} | {mean(x, 't_rel_percent'):.2f} | "
                 f"{mean(x, 'r_rel_deg_per_100m'):.2f} | {ms_st:.0f} |")
    L += ["", f"Means over sequences {', '.join(common)}.", "",
          "| Seq | Offline t_rel | Stream refined t_rel | Stream arrival t_rel | Offline ATE | Stream refined ATE | Stream arrival ATE |",
          "|---|---|---|---|---|---|---|"]
    for s in common:
        so, sr, sa = off[s]["scores"], st[s]["scores_refined"], st[s]["scores_arrival"]
        L.append(f"| {s} | {so['t_rel_percent']:.2f} | {sr['t_rel_percent']:.2f} | {sa['t_rel_percent']:.2f} | "
                 f"{so['ate_m']:.2f} | {sr['ate_m']:.2f} | {sa['ate_m']:.2f} |")
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
