"""Build the site's benchmark page (results.html) from the benchmark outputs. Cells for runs not done yet stay empty.

  python kitti/benchmark/build_results_page.py --bench outputs/bench --kitti ../kitti/dataset --site ../../kitti-solv3r

Reads outputs/bench/{offline,stream}/seqXX/run.json (+ trajectory.png), drift/drift.json, segment_scale/segment_scale.json,
depth/depth.json and the plots; copies the plots to <site>/assets/bench/; writes <site>/results.html.
The page has one tab per topic (Overview, Camera pose, Scale drift, Depth, vs published, Ablations, Method), with
Offline / Streaming switches inside; each tab has its own link (results.html#pose, ...).
"""
import argparse
import json
import os
import shutil
import sys
from datetime import date

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import read_kitti_poses  # noqa: E402

SEQS = [f"{i:02d}" for i in range(11)]
LOOPS = {"00", "02", "05", "06", "07", "08", "09"}
HOSTED = {"00", "01", "03", "04", "06", "07"}
# arXiv 2612.10353 ("Position Matters in the Overlap", Bae et al.), Table 2: ATE RMSE (m) after global Sim(3)
# alignment. VGGT-Long: the authors' re-run (L = 60, O = 30, with loop closure); VGGT-Motion: copied from its paper.
PUB = {"VGGT-Long": dict(zip(SEQS, [8.65, 57.17, 53.31, 8.92, 4.48, 9.78, 4.67, 2.64, 74.32, 32.23, 27.78])),
       "VGGT-Motion": dict(zip(SEQS, [6.79, 83.29, 66.48, 7.08, 2.78, 7.63, 4.06, 3.72, 39.93, 28.77, 15.35]))}
LOOP_FREE = ["01", "03", "04", "10"]


def load(path):
    return json.load(open(path)) if os.path.isfile(path) else None


def f(x, d=2, suffix=""):
    return "" if x is None else f"{x:.{d}f}{suffix}"


def table(head, rows, foot=None, text=(), cls="num"):
    """A numeric table; `text` = indices of text columns (left-aligned, proportional font)."""
    t = lambda i: ' class="t"' if i in text else ""
    h = "".join(f'<th scope="col"{t(i)}>{c}</th>' for i, c in enumerate(head))
    b = "".join("<tr>" + "".join(f"<td{t(i)}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    ft = ("<tfoot>" + "".join("<tr>" + "".join(f"<td{t(i)}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in foot)
          + "</tfoot>") if foot else ""
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody>{ft}</table></div>'


def toggle(group, options, default):
    """A segmented switch; panels below carry data-show="<mode> ..." and live inside data-group="<group>"."""
    btns = "".join(f'<button type="button" data-mode="{k}" aria-pressed="{str(k == default).lower()}">{label}</button>'
                   for k, label in options)
    return f'<div class="switch" role="group" aria-label="View" data-for="{group}">{btns}</div>'


def figure(src, alt, cap, wide=True):
    if not src:
        return ""
    return (f'<figure class="plot{" wide" if wide else ""}"><a href="{src}" target="_blank" rel="noopener">'
            f'<img loading="lazy" src="{src}" alt="{alt}"></a><figcaption>{cap}</figcaption></figure>')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--kitti", required=True, help="KITTI root with poses/ (all 11 ground-truth files)")
    ap.add_argument("--site", required=True)
    a = ap.parse_args()
    B = a.bench
    assets = os.path.join(a.site, "assets", "bench")
    os.makedirs(assets, exist_ok=True)

    off = {s: load(os.path.join(B, "offline", f"seq{s}", "run.json")) for s in SEQS}
    st = {s: load(os.path.join(B, "stream", f"seq{s}", "run.json")) for s in SEQS}
    st = {s: (r if r and r.get("finished") else None) for s, r in st.items()}
    drift = load(os.path.join(B, "drift", "drift.json")) or {}
    seg = (load(os.path.join(B, "segment_scale", "segment_scale.json")) or {}).get("results", {})
    depth = (load(os.path.join(B, "depth", "depth.json")) or {}).get("results", {})
    km = {}
    for s in SEQS:
        p = os.path.join(a.kitti, "poses", f"{s}.txt")
        if os.path.isfile(p):
            g = read_kitti_poses(p)[:, :3, 3]
            km[s] = float(np.linalg.norm(np.diff(g, axis=0), axis=1).sum() / 1000)
    done = [s for s in SEQS if off[s]]
    sdone = [s for s in SEQS if st[s]]
    common = [s for s in SEQS if off[s] and st[s]]
    missing = [s for s in SEQS if s not in done]

    for old in os.listdir(assets):                      # rebuilt from scratch each time
        os.remove(os.path.join(assets, old))

    def copy(src, name):
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(assets, name))
            return f"assets/bench/{name}"
        return None

    traj_off = {s: copy(os.path.join(B, "offline", f"seq{s}", "trajectory.png"), f"traj_offline_{s}.png") for s in SEQS}
    traj_st = {s: copy(os.path.join(B, "stream", f"seq{s}", "trajectory.png"), f"traj_stream_{s}.png") for s in SEQS}
    img_drift = copy(os.path.join(B, "drift", "drift_vs_distance.png"), "drift_vs_distance.png")
    img_height = copy(os.path.join(B, "drift", "height_error.png"), "height_error.png")
    img_seg = copy(os.path.join(B, "segment_scale", "segment_scale.png"), "segment_scale.png")
    img_overlay = copy(os.path.join(B, "depth", "overlay_07_000400.png"), "depth_overlay_07.png")

    om = lambda k: float(np.mean([off[s]["scores"][k] for s in done]))
    sm = lambda key, k, seqs=None: float(np.mean([st[s][key][k] for s in (seqs or sdone)]))
    ms_off = sum(off[s]["seconds"] for s in common) * 1000 / max(1, sum(off[s]["frames"] for s in common))
    ms_st = sum(st[s]["wall_s"] for s in common) * 1000 / max(1, sum(st[s]["frames_done"] for s in common))

    # ------------------------------------------------------------------ pose
    rows = []
    for s in SEQS:
        r = off[s]
        sc = r["scores"] if r else {}
        rows.append([f"{s}{'*' if s == '00' else ''}", f(km.get(s)), "yes" if s in LOOPS else "no",
                     str(r["frames"]) if r else "", f(sc.get("ate_m")), f(sc.get("t_rel_percent")),
                     f(sc.get("r_rel_deg_per_100m")), f(r["seconds"], 0) if r else ""])
    pose_off = table(["Seq", "Length (km)", "Loops", "Frames", "ATE (m)", "t<sub>rel</sub> (%)", "r<sub>rel</sub> (°/100 m)",
                      "GPU time (s)"], rows,
                     [[f"<b>Mean · {len(done)} runs</b>", f(sum(km[s] for s in done)), "", str(sum(off[s]["frames"] for s in done)),
                       f"<b>{om('ate_m'):.2f}</b>", f"<b>{om('t_rel_percent'):.2f}</b>", f"<b>{om('r_rel_deg_per_100m'):.2f}</b>",
                       f(sum(off[s]["seconds"] for s in done), 0)]], text={2})

    srows = []
    for s in SEQS:
        r = st[s]
        rf, ar = (r["scores_refined"], r["scores_arrival"]) if r else ({}, {})
        srows.append([s, str(r["frames_done"]) if r else "", f(rf.get("ate_m")), f(rf.get("t_rel_percent")),
                      f(rf.get("r_rel_deg_per_100m")), f(ar.get("ate_m")), f(ar.get("t_rel_percent")),
                      f(ar.get("r_rel_deg_per_100m")), f(r["ms_per_frame_wall"], 0) if r else "", f(r["peak_gpu_gb"]) if r else ""])
    pose_st = table(["Seq", "Frames", "Refined ATE (m)", "t<sub>rel</sub> (%)", "r<sub>rel</sub>", "On-arrival ATE (m)",
                     "t<sub>rel</sub> (%)", "r<sub>rel</sub>", "ms / frame", "GPU (GB)"], srows,
                    [[f"<b>Mean · {len(sdone)} runs</b>", str(sum(st[s]["frames_done"] for s in sdone)),
                      f"<b>{sm('scores_refined', 'ate_m'):.2f}</b>", f"<b>{sm('scores_refined', 't_rel_percent'):.2f}</b>",
                      f"<b>{sm('scores_refined', 'r_rel_deg_per_100m'):.2f}</b>", f(sm("scores_arrival", "ate_m")),
                      f(sm("scores_arrival", "t_rel_percent")), f(sm("scores_arrival", "r_rel_deg_per_100m")),
                      f(ms_st, 0), f(max(st[s]["peak_gpu_gb"] for s in sdone))]] if sdone else None)

    summary = table(["Mode", "Uses", "ATE (m)", "t<sub>rel</sub> (%)", "r<sub>rel</sub> (°/100 m)", "ms / frame"], [
        ["<b>Offline windows</b>", "past + future within a 32-view window", f(np.mean([off[s]["scores"]["ate_m"] for s in common])),
         f(np.mean([off[s]["scores"]["t_rel_percent"] for s in common])),
         f(np.mean([off[s]["scores"]["r_rel_deg_per_100m"] for s in common])), f(ms_off, 0)],
        ["Streaming L8, refined", "past + a little future", f(sm("scores_refined", "ate_m", common)),
         f(sm("scores_refined", "t_rel_percent", common)), f(sm("scores_refined", "r_rel_deg_per_100m", common)), f(ms_st, 0)],
        ["Streaming L8, on arrival", "past only (real time)", f(sm("scores_arrival", "ate_m", common)),
         f(sm("scores_arrival", "t_rel_percent", common)), f(sm("scores_arrival", "r_rel_deg_per_100m", common)), f(ms_st, 0)]],
        text={1})
    crows = []
    for s in SEQS:
        o, r = off[s], st[s]
        gap = f(r["scores_refined"]["t_rel_percent"] / o["scores"]["t_rel_percent"], 1, "×") if (o and r) else ""
        crows.append([s, f(o["scores"]["t_rel_percent"]) if o else "", f(r["scores_refined"]["t_rel_percent"]) if r else "",
                      f(r["scores_arrival"]["t_rel_percent"]) if r else "", gap, f(o["scores"]["ate_m"]) if o else "",
                      f(r["scores_refined"]["ate_m"]) if r else "", f(r["scores_arrival"]["ate_m"]) if r else ""])
    compare = table(["Seq", "Offline t<sub>rel</sub>", "Streaming refined", "Streaming on arrival", "Streaming ÷ offline",
                     "Offline ATE", "Refined ATE", "On-arrival ATE"], crows)

    def tiles(traj, scores_of, label):
        out = []
        for s in SEQS:
            sc = scores_of(s)
            if traj[s] and sc:
                link = f' · <a href="index.html#seq={s}">drive</a>' if s in HOSTED else ""
                out.append(f'<figure class="tile"><a href="{traj[s]}" target="_blank" rel="noopener"><img loading="lazy" '
                           f'src="{traj[s]}" alt="Sequence {s}, {label}: estimated and true trajectory"></a><figcaption>'
                           f'<b>{s}</b><span>t<sub>rel</sub> {sc["t_rel_percent"]:.1f} % · ATE {sc["ate_m"]:.1f} m{link}</span>'
                           f'</figcaption></figure>')
            else:
                out.append(f'<figure class="tile empty"><div class="ph">not run yet</div><figcaption><b>{s}</b>'
                           f'<span>{km.get(s, 0):.2f} km</span></figcaption></figure>')
        return f'<div class="tiles">{"".join(out)}</div>'

    tiles_off = tiles(traj_off, lambda s: off[s]["scores"] if off[s] else None, "offline")
    tiles_st = tiles(traj_st, lambda s: st[s]["scores_refined"] if st[s] else None, "streaming")

    # ------------------------------------------------------------------ drift
    jrows = []
    for s in SEQS:
        x = drift.get(s, {}).get("summary")
        jrows.append([s, f(x["median_window_ate_m"]) if x else "", f(x["D_last"]) if x else "",
                      f(100 * x["join_log_err_mean"], 2, " %") if x else "", f(100 * x["join_log_err_std"], 1, " %") if x else "",
                      (f"{x['join_share_negative']:.0%}" + (' <span class="tag">bias</span>' if x["join_bias_significant"] else ""))
                      if x else "", f(x["height_err_m"]["end"], 1) if x else ""])
    drift_off = table(["Seq", "Error inside one window (m)", "Map scale at end, D", "Scale change per join, mean",
                       "per join, sd", "Joins that shrink", "Height error at end (m)"], jrows)
    grows = []
    for s in SEQS:
        g = seg.get(s)
        grows.append([s, f(g["offline_D_end"]) if g else "", f(g["stream_D_end"]) if g else "",
                      f(g["offline_abs_log_D_mean"], 3) if g else "", f(g["stream_abs_log_D_mean"], 3) if g else "",
                      f(g["offline_seg_log_sd"], 3) if g else "", f(g["stream_seg_log_sd"], 3) if g else "",
                      f(g["stream_seg_log_sd"] / g["offline_seg_log_sd"], 1, "×") if g else ""])
    drift_cmp = table(["Seq", "D at end, offline", "D at end, streaming", "Mean |ln D|, offline", "Mean |ln D|, streaming",
                       "Jitter, offline", "Jitter, streaming", "Streaming ÷ offline"], grows)

    # ------------------------------------------------------------------ depth
    drows = []
    for s in SEQS:
        x = depth.get(s)
        drows.append([s, str(x["frames"]) if x else "", f(x["A"]["abs_rel"], 3) if x else "", f(x["A"]["rmse"]) if x else "",
                      f(x["A"]["d1"], 3) if x else "", f(x["B"]["abs_rel"], 3) if x else "", f(x["B"]["rmse"]) if x else "",
                      f(x["B"]["d1"], 3) if x else ""])
    allf = depth.get("_all_frames")
    depth_tbl = table(["Seq", "Frames", "A · AbsRel", "A · RMSE (m)", "A · δ&lt;1.25", "B · AbsRel", "B · RMSE (m)",
                       "B · δ&lt;1.25"], drows,
                      [[f"<b>All · {allf['frames']}</b>", "", f"<b>{allf['A']['abs_rel']:.3f}</b>", f(allf["A"]["rmse"]),
                        f(allf["A"]["d1"], 3), f"<b>{allf['B']['abs_rel']:.3f}</b>", f(allf["B"]["rmse"]),
                        f(allf["B"]["d1"], 3)]] if allf else None)

    # ------------------------------------------------------------------ published
    def pub_rows(seqs):
        return [[s + (' <span class="tag">loop</span>' if s in LOOPS else ""), f(off[s]["scores"]["ate_m"]) if off[s] else "",
                 f(PUB["VGGT-Long"][s]), f(PUB["VGGT-Motion"][s])] for s in seqs]
    ours_lf = [off[s]["scores"]["ate_m"] for s in LOOP_FREE if off[s]]
    lfm = lambda k: float(np.mean([PUB[k][s] for s in LOOP_FREE]))
    pub_lf = table(["Seq", "Ours", "VGGT-Long", "VGGT-Motion"], pub_rows(LOOP_FREE),
                   [["<b>Mean</b>", f"<b>{np.mean(ours_lf):.2f}</b>" if len(ours_lf) == len(LOOP_FREE) else "",
                     f(lfm("VGGT-Long")), f(lfm("VGGT-Motion"))]])
    pub_all = table(["Seq", "Ours", "VGGT-Long", "VGGT-Motion"], pub_rows(SEQS))

    # ------------------------------------------------------------------ ablations
    # outputs/bench/ablation/<variant>/seqXX/run.json and <variant>_drift/drift.json (kitti/scripts/ablations.ps1)
    VARIANTS = [("base", "Frozen protocol: 32-view windows, 16 calls, joins fitted on all 12 shared views"),
                ("trim3", "Joins fitted on the middle of the overlap only (3 views dropped at each end)"),
                ("calls32", "32 solver calls instead of 16")]
    av = {"base": (off, drift)}
    for v, _ in VARIANTS[1:]:
        av[v] = ({s: load(os.path.join(B, "ablation", v, f"seq{s}", "run.json")) for s in SEQS},
                 load(os.path.join(B, "ablation", f"{v}_drift", "drift.json")) or {})
    # means over the sequences every variant has finished, so the rows compare like with like
    abl_seqs = [s for s in done if all(av[v][0].get(s) for v, _ in VARIANTS)]
    def amean(v, k):
        return float(np.mean([av[v][0][s]["scores"][k] for s in abl_seqs])) if abl_seqs else None
    def dmean(v):
        dd = av[v][1]
        x = [abs(np.log(dd[s]["summary"]["D_last"])) for s in abl_seqs if s in dd]
        return float(np.mean(x)) if x and len(x) == len(abl_seqs) else None
    abl_rows = []
    for v, label in VARIANTS:
        t = amean(v, "t_rel_percent")
        dt = "" if v == "base" or t is None else f"{100 * (t / amean('base', 't_rel_percent') - 1):+.0f} %"
        abl_rows.append([label, f(amean(v, "ate_m")), f(t), dt, f(amean(v, "r_rel_deg_per_100m")), f(dmean(v), 3)])
    abl = table(["Variant: one change from the frozen protocol", "ATE (m)", "t<sub>rel</sub> (%)", "t<sub>rel</sub> vs frozen",
                 "r<sub>rel</sub> (°/100 m)", "Mean |ln D| at end"], abl_rows, text={0})
    abl_note = (f"Means over the {len(abl_seqs)} sequences all variants have finished ({', '.join(abl_seqs)})."
                if abl_seqs else "No variant has finished a sequence yet.")
    def tcell(v, s):
        r = av[v][0].get(s)
        return f(r["scores"]["t_rel_percent"]) if r else ""
    abl_seq = table(["Seq", "Frozen t<sub>rel</sub> (%)", "Trimmed joins", "32 calls", "Frozen ATE (m)", "Trimmed joins",
                     "32 calls"],
                    [[s, tcell("base", s), tcell("trim3", s), tcell("calls32", s),
                      f((av["base"][0].get(s) or {}).get("scores", {}).get("ate_m")),
                      f((av["trim3"][0].get(s) or {}).get("scores", {}).get("ate_m")),
                      f((av["calls32"][0].get(s) or {}).get("scores", {}).get("ate_m"))] for s in SEQS])
    abl_done = all(av[v][0].get(s) for v, _ in VARIANTS for s in SEQS)

    # ------------------------------------------------------------------ overview numbers
    win_med = [drift[s]["summary"]["median_window_ate_m"] for s in done if s in drift]
    rr = [off[s]["scores"]["r_rel_deg_per_100m"] for s in done]
    jm = [abs(100 * drift[s]["summary"]["join_log_err_mean"]) for s in done if s in drift]
    jit = [seg[s]["stream_seg_log_sd"] / seg[s]["offline_seg_log_sd"] for s in common if s in seg]
    gaps = [st[s]["scores_refined"]["t_rel_percent"] / off[s]["scores"]["t_rel_percent"] for s in common]
    off_t = float(np.mean([off[s]["scores"]["t_rel_percent"] for s in common]))
    st_t = sm("scores_refined", "t_rel_percent", common)
    chips = "".join(f'<span class="chip{" on" if s in done else ""}" title="{"run" if s in done else "not run yet"}">{s}</span>'
                    for s in SEQS)

    # what the 3D viewer holds (data/sequences.json; "calls" = solver calls of that reconstruction)
    idx_path = os.path.join(a.site, "data", "sequences.json")
    viewer = {e["seq"]: e for e in json.load(open(idx_path))} if os.path.isfile(idx_path) else {}
    tr = {s: off[s]["scores"]["t_rel_percent"] for s in done}
    lo_s, hi_s = min(tr, key=tr.get), max(tr, key=tr.get)
    coverage = (f"All 11 sequences are run, but they differ widely (t<sub>rel</sub> {tr[lo_s]:.1f} % on {lo_s} to "
                f"{tr[hi_s]:.1f} % on {hi_s}), so the means lean on a few hard drives."
                if not missing else f"{len(done)} of 11 sequences so far ({', '.join(missing)} to come); the means will change.")
    not_in = [s for s in SEQS if s not in viewer]
    viewer_note = (f"The 3D viewer holds {len(viewer)} of the 11 sequences ({', '.join(sorted(viewer))})"
                   + (f"; {', '.join(not_in)} are left out to stay under the GitHub Pages 1 GB limit" if not_in else "")
                   + ".") if viewer else ""
    # sensitivity, from the 32-call ablation: per-sequence change in t_rel against the frozen 16 calls
    c32 = av["calls32"][0]
    ch = {s: 100 * (c32[s]["scores"]["t_rel_percent"] / off[s]["scores"]["t_rel_percent"] - 1) for s in done if c32.get(s)}
    sensitivity = ("Settings chosen on a 230 m clip; per-sequence results are sensitive to them: 32 solver calls instead of 16 "
                   f"change t<sub>rel</sub> by {min(ch.values()):+.0f} % to {max(ch.values()):+.0f} % per sequence for a "
                   f"{100 * (amean('calls32', 't_rel_percent') / amean('base', 't_rel_percent') - 1):+.0f} % change in the mean "
                   "(see Ablations)." if ch and abl_seqs else
                   "Settings chosen on a 230 m clip; per-sequence results are sensitive to them.")

    page = PAGE.format(
        coverage=coverage, viewer_note=viewer_note, sensitivity=sensitivity,
        abl_note=abl_note, abl_seq=abl_seq, abl_status="" if abl_done else " (running)",
        n_done=len(done), km_done=f"{sum(km[s] for s in done):.1f}", missing=", ".join(missing) or "none", chips=chips,
        mean_r=f"{om('r_rel_deg_per_100m'):.2f}", r_lo=f"{min(rr):.2f}", r_hi=f"{max(rr):.2f}",
        win_lo=f"{min(win_med):.2f}", win_hi=f"{max(win_med):.2f}", mean_t=f"{om('t_rel_percent'):.1f}",
        d00=f"{drift['00']['summary']['D_last']:.2f}" if "00" in drift else "–",
        ratio=f"{st_t / off_t:.1f}", off_t=f"{off_t:.1f}", st_t=f"{st_t:.1f}", speed=f"{ms_st / ms_off:.1f}",
        join_lo=f"{min(jm):.1f}", join_hi=f"{max(jm):.1f}", jit_med=f"{np.median(jit):.0f}", gap_lo=f"{min(gaps):.1f}",
        gap_hi=f"{max(gaps):.1f}", lf_ours=f"{np.mean(ours_lf):.1f}" if ours_lf else "–", lf_vl=f"{lfm('VGGT-Long'):.1f}",
        lf_vm=f"{lfm('VGGT-Motion'):.1f}", depth_a=f"{allf['A']['abs_rel']:.3f}" if allf else "–",
        depth_b=f"{allf['B']['abs_rel']:.3f}" if allf else "–", common=", ".join(common),
        summary=summary, pose_off=pose_off, pose_st=pose_st, compare=compare, tiles_off=tiles_off, tiles_st=tiles_st,
        drift_off=drift_off, drift_cmp=drift_cmp, depth_tbl=depth_tbl, pub_lf=pub_lf, pub_all=pub_all, abl=abl,
        fig_drift=figure(img_drift, "Scale drift D of the joined offline map against distance, one line per sequence",
                         "Scale of the joined offline map against distance (log scale; 1 = no drift)."),
        fig_height=figure(img_height, "Estimated minus true camera height against distance",
                          "Height error after the alignment: the estimate also drifts vertically."),
        fig_seg=figure(img_seg, "Scale drift on 32-frame segments, offline and streaming, per sequence",
                       "The same scale measure for both modes: offline (blue) drifts smoothly; streaming (orange) jumps."),
        fig_overlay=figure(img_overlay, "LiDAR projected on a frame of sequence 07, Solv3R depth, and the error at LiDAR pixels",
                           "Projection check (sequence 07, frame 400). Blue edges: LiDAR–camera parallax at object boundaries, "
                           "kept in the scores."),
        code="https://github.com/JanakaDilshanSendnayake/kitti-solv3r/tree/benchmark/kitti", today=date.today().isoformat(),
    )
    with open(os.path.join(a.site, "results.html"), "w", encoding="utf-8") as fh:
        fh.write(page)
    print(f"wrote {os.path.join(a.site, 'results.html')} ({len(done)} of 11 sequences) and {len(os.listdir(assets))} files "
          f"in {assets}")


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Solv3R KITTI benchmark</title>
<meta name="description" content="Monocular Solv3R on KITTI odometry: camera pose, offline vs streaming, scale drift and depth against LiDAR.">
<link rel="stylesheet" href="assets/viewer.css?v=5">
<style>
html,body{{overflow:auto}}
body{{background:var(--bg);min-height:100%}}
main{{max-width:1080px;margin:0 auto;padding:8px 20px 64px}}
.hero{{padding:26px 0 6px}}
.hero h1{{font-size:26px;margin:0 0 8px;letter-spacing:-.3px}}
.hero p{{color:var(--muted);font-size:14.5px;line-height:1.55;margin:0;max-width:780px}}
.hero p b{{color:var(--text);font-weight:600}}
.coverage{{max-width:100%;display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-top:14px;font-size:12px;color:var(--faint)}}
.chip{{font-family:var(--mono);font-size:11.5px;padding:3px 7px;border-radius:6px;border:1px dashed var(--border);color:var(--faint)}}
.chip.on{{border:1px solid rgba(76,194,255,.5);color:var(--accent);background:rgba(76,194,255,.08)}}

.tabs{{position:sticky;top:52px;z-index:5;background:var(--bg);display:flex;gap:2px;overflow-x:auto;scrollbar-width:none;
  border-bottom:1px solid var(--border);margin:18px 0 22px;padding-top:6px}}
.tabs::-webkit-scrollbar{{display:none}}
.tabs button{{border:0;background:none;color:var(--muted);padding:10px 14px;font-size:13.5px;cursor:pointer;white-space:nowrap;
  border-bottom:2px solid transparent;margin-bottom:-1px}}
.tabs button:hover{{color:var(--text)}}
.tabs button[aria-selected=true]{{color:var(--text);border-bottom-color:var(--accent);font-weight:600}}
.tabs button:focus-visible,.switch button:focus-visible{{outline:2px solid var(--accent);outline-offset:-2px;border-radius:6px}}
[role=tabpanel][hidden],.mode[hidden]{{display:none!important}}

.bar{{display:flex;align-items:flex-end;justify-content:space-between;gap:12px;flex-wrap:wrap;margin:4px 0 12px}}
.bar h2{{font-size:18px;margin:0}}
.bar > div{{flex:1 1 300px;min-width:0}}
.bar p{{margin:4px 0 0;color:var(--muted);font-size:13.5px;max-width:640px;line-height:1.5}}
.bar .switch{{flex:none;max-width:100%;overflow-x:auto}}
.switch{{display:inline-flex;background:var(--panel-solid);border:1px solid var(--border);border-radius:10px;padding:3px}}
.switch button{{border:0;background:none;color:var(--muted);padding:7px 13px;border-radius:7px;font-size:13px;cursor:pointer}}
.switch button:hover{{color:var(--text)}}
.switch button[aria-pressed=true]{{background:var(--accent);color:var(--accent-ink);font-weight:600}}

.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:0 0 20px}}
.card{{background:var(--panel-solid);border:1px solid var(--border);border-radius:12px;padding:14px 16px}}
.card b{{display:block;font-family:var(--mono);font-size:21px;color:var(--text);margin-bottom:4px;font-variant-numeric:tabular-nums}}
.card span{{color:var(--muted);font-size:12.5px;line-height:1.45}}
.points{{display:grid;gap:10px;margin:0 0 22px;padding:0;list-style:none}}
.points li{{background:var(--panel-solid);border:1px solid var(--border);border-left:3px solid var(--accent);border-radius:10px;
  padding:11px 14px;color:var(--muted);font-size:13.5px;line-height:1.55}}
.points li b{{color:var(--text);font-weight:600}}
h3{{font-size:14px;margin:24px 0 8px}}

.tw{{overflow-x:auto;border:1px solid var(--border);border-radius:10px;margin:0 0 8px}}
table{{border-collapse:collapse;width:100%;font-size:13px;min-width:600px}}
th{{text-align:left;color:var(--faint);font-weight:600;font-size:11px;letter-spacing:.3px;padding:9px 10px;
  background:rgba(255,255,255,.03);border-bottom:1px solid var(--border);vertical-align:bottom}}
td{{padding:7px 10px;border-bottom:1px solid var(--border);color:var(--text)}}
tbody tr:last-child td{{border-bottom:0}}
table.num td:not(:first-child),table.num th:not(:first-child){{text-align:right;font-family:var(--mono);font-variant-numeric:tabular-nums}}
table.num td.t,table.num th.t{{text-align:left;font-family:var(--font);color:var(--muted)}}
tbody tr:hover td{{background:rgba(255,255,255,.025)}}
tfoot td{{background:rgba(76,194,255,.06);border-top:1px solid var(--border);border-bottom:0}}
td:empty::after{{content:"–";color:var(--faint)}}
.tag{{font-family:var(--font);font-size:10.5px;color:var(--car);border:1px solid rgba(255,181,71,.4);border-radius:5px;padding:0 5px;margin-left:4px}}
.note{{font-size:12.5px;color:var(--faint);line-height:1.55;margin:6px 0 0;max-width:820px}}
.note b{{color:var(--muted)}}

.tiles{{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px}}
.tile{{margin:0;background:var(--panel-solid);border:1px solid var(--border);border-radius:10px;overflow:hidden}}
.tile img{{width:100%;aspect-ratio:1;object-fit:contain;background:#fff;display:block}}
.tile .ph{{aspect-ratio:1;display:grid;place-items:center;color:var(--faint);font-size:12.5px;
  background:repeating-linear-gradient(45deg,rgba(255,255,255,.025) 0 10px,transparent 10px 20px)}}
.tile figcaption{{padding:7px 10px;font-size:12px;color:var(--muted);display:flex;justify-content:space-between;gap:6px;flex-wrap:wrap}}
.tile figcaption b{{color:var(--text);font-family:var(--mono)}}
.tile.empty figcaption{{color:var(--faint)}}

figure.plot{{margin:14px 0;background:#fff;border-radius:10px;padding:8px}}
figure.plot img{{width:100%;display:block}}
figure.plot figcaption{{color:#374151;font-size:12.5px;padding:6px 4px 2px}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
.method dl{{display:grid;grid-template-columns:150px 1fr;gap:8px 18px;margin:0;font-size:13.5px}}
.method dt{{color:var(--faint);font-size:11.5px;letter-spacing:.4px;padding-top:2px}}
.method dd{{margin:0;color:var(--text);line-height:1.5}}
.method ul{{color:var(--muted);font-size:13.5px;line-height:1.6;padding-left:18px}}
code{{font-family:var(--mono);font-size:12.5px;background:rgba(255,255,255,.06);padding:1px 5px;border-radius:4px}}
pre{{background:var(--panel-solid);border:1px solid var(--border);border-radius:10px;padding:12px 14px;overflow-x:auto;font-size:12.5px;color:var(--text)}}
footer.page{{margin-top:40px;padding-top:14px;border-top:1px solid var(--border);color:var(--faint);font-size:12px;line-height:1.6}}
@media (max-width:860px){{.cards{{grid-template-columns:1fr 1fr}} .grid2{{grid-template-columns:1fr}}}}
@media (max-width:560px){{.cards{{grid-template-columns:1fr}} .method dl{{grid-template-columns:1fr}} .hero h1{{font-size:21px}} main{{padding:4px 16px 48px}}}}
</style>
</head>
<body>
<header class="sitebar">
  <a class="sitebrand" href="index.html">Solv3R · KITTI</a>
  <nav class="sitetabs" aria-label="Site">
    <a href="index.html">3D viewer</a>
    <a href="results.html" aria-current="page">Benchmark</a>
  </nav>
  <a class="sitecode" href="{code}" target="_blank" rel="noopener">Code ↗</a>
</header>
<main>
<section class="hero">
  <h1>Benchmark: monocular Solv3R on KITTI odometry</h1>
  <p>Camera pose, depth and scale drift from a <b>single colour camera</b>, over whole KITTI drives: {n_done} of the 11 sequences
    with ground truth so far ({km_done} km). Empty cells are runs not done yet.</p>
  <div class="coverage" aria-label="Sequences run">{chips}<span>· {n_done} of 11 run</span></div>
</section>

<div class="tabs" role="tablist" aria-label="Benchmark sections">
  <button role="tab" id="t-overview" aria-controls="panel-overview" aria-selected="true">Overview</button>
  <button role="tab" id="t-pose" aria-controls="panel-pose" aria-selected="false" tabindex="-1">Camera pose</button>
  <button role="tab" id="t-drift" aria-controls="panel-drift" aria-selected="false" tabindex="-1">Scale drift</button>
  <button role="tab" id="t-depth" aria-controls="panel-depth" aria-selected="false" tabindex="-1">Depth</button>
  <button role="tab" id="t-published" aria-controls="panel-published" aria-selected="false" tabindex="-1">vs published</button>
  <button role="tab" id="t-ablations" aria-controls="panel-ablations" aria-selected="false" tabindex="-1">Ablations</button>
  <button role="tab" id="t-method" aria-controls="panel-method" aria-selected="false" tabindex="-1">Method</button>
</div>

<section role="tabpanel" id="panel-overview" aria-labelledby="t-overview">
  <div class="cards">
    <div class="card"><b>{mean_r}°</b><span>rotation drift per 100 m (mean): rotation stays accurate</span></div>
    <div class="card"><b>{win_lo}–{win_hi} m</b><span>error inside one 32-view window: each solve is accurate on its own</span></div>
    <div class="card"><b>{mean_t} %</b><span>translation drift (mean): the error is mostly scale</span></div>
    <div class="card"><b>{ratio}× lower</b><span>drift offline than streaming ({off_t} % vs {st_t} %), {speed}× faster</span></div>
  </div>
  <ul class="points">
    <li><b>Rotation is fine; scale is the problem.</b> Rotation drift stays at {r_lo}–{r_hi}°/100 m while translation drift grows with
      length and speed: the sequence 00 map ends at {d00}× its true size. Depth agrees: AbsRel {depth_a} per frame, {depth_b} with one scale per sequence.</li>
    <li><b>The joins are not the cause.</b> Each join adds {join_lo}–{join_hi} % of scale error on average, and these accumulate; but
      streaming, which has no joins, drifts as much or more, with about {jit_med}× more jitter. The limit is the model's scale consistency over a long drive.</li>
    <li><b>Offline beats streaming on every sequence</b>, by {gap_lo}× to {gap_hi}× in translation drift; streaming's refined poses are no
      better than its real-time ones.</li>
    <li><b>Without loops</b> (01, 03, 04, 10), mean ATE is <b>{lf_ours} m</b>, against {lf_vl} m published for VGGT-Long (with loop closure)
      and {lf_vm} m for VGGT-Motion: indicative only, the setups differ.</li>
  </ul>
  <h3>Offline vs streaming at a glance <span class="note">· sequences {common}</span></h3>
  {summary}
</section>

<section role="tabpanel" id="panel-pose" aria-labelledby="t-pose" hidden data-group="pose">
  <div class="bar"><div><h2>Camera pose</h2><p>ATE and KITTI drift after one Sim(3) alignment per sequence; same frames for both modes.</p></div>
    {toggle_pose}</div>
  <div class="mode" data-show="offline">
    {pose_off}
    <p class="note">* Frames 0–299 of sequence 00 were the dev clip used to choose the settings.</p>
    <h3>Trajectories: estimate (blue) and ground truth (black)</h3>{tiles_off}
  </div>
  <div class="mode" data-show="streaming" hidden>
    {pose_st}
    <p class="note"><b>On arrival</b>: answered as each frame arrives (real time). <b>Refined</b>: updated once more as it leaves the recent window.</p>
    <h3>Trajectories: estimate on arrival and refined, ground truth (black)</h3>{tiles_st}
  </div>
  <div class="mode" data-show="compare" hidden>
    {summary}
    <h3>Per sequence</h3>{compare}
  </div>
</section>

<section role="tabpanel" id="panel-drift" aria-labelledby="t-drift" hidden data-group="drift">
  <div class="bar"><div><h2>Where the scale drift comes from</h2><p><b>D</b> = map scale relative to the start (1 = no drift, 0.5 = half
    size). Ground truth is used for this analysis only.</p></div>{toggle_drift}</div>
  <div class="mode" data-show="offline">
    {drift_off}
    <p class="note">“Scale change per join” is the change in ln D at each join (−1 % ≈ the map shrinks 1 % there). <span class="tag">bias</span>
      = the mean is more than two standard errors from 0.</p>
    <div class="grid2">{fig_drift}{fig_height}</div>
  </div>
  <div class="mode" data-show="compare" hidden>
    {drift_cmp}
    <p class="note">Both trajectories cut into consecutive 32-frame stretches, each fitted to the ground truth for its scale. Jitter = standard
      deviation of the change in ln scale between neighbouring stretches.</p>
    {fig_seg}
  </div>
</section>

<section role="tabpanel" id="panel-depth" aria-labelledby="t-depth" hidden>
  <div class="bar"><div><h2>Depth against LiDAR</h2><p>Every 10th frame, offline depth vs Velodyne projected into the colour camera (0–80 m,
    every LiDAR pixel). <b>A</b>: each frame scaled by its median (shape). <b>B</b>: one scale per sequence from the pose alignment (includes drift).</p></div></div>
  {depth_tbl}
  <p class="note">Solv3R's depth is z-depth (checked). Not comparable with Eigen-split depth benchmarks (different frames and ground truth).</p>
  {fig_overlay}
</section>

<section role="tabpanel" id="panel-published" aria-labelledby="t-published" hidden data-group="published">
  <div class="bar"><div><h2>Comparison with published numbers</h2><p>ATE (m) after one Sim(3) alignment. Fair only where loop closure
    cannot help: the sequences without loops.</p></div>{toggle_pub}</div>
  <div class="mode" data-show="loopfree">{pub_lf}</div>
  <div class="mode" data-show="all" hidden>{pub_all}<p class="note">On <span class="tag">loop</span> sequences most of the gap is loop
    closure, which this pipeline does not have.</p></div>
  <p class="note">Published: <a href="https://arxiv.org/abs/2612.10353" target="_blank" rel="noopener">Bae et al., arXiv:2612.10353</a>,
    Table 2. VGGT-Long: their re-run (60-frame chunks, overlap 30, <b>with loop closure</b>, every frame, bf16, RTX 4090). VGGT-Motion:
    copied from its paper (settings not stated). Ours: every 2nd frame, 32-view windows, no loop closure, fp16 on a laptop GPU.</p>
</section>

<section role="tabpanel" id="panel-ablations" aria-labelledby="t-ablations" hidden>
  <div class="bar"><div><h2>Ablations{abl_status}</h2><p>One change at a time from the frozen protocol, on every sequence.
    Bae et al. find that frames near an overlap's boundaries align worse; the first variant tests whether that drives the drift here.</p></div></div>
  {abl}
  <p class="note">{abl_note} D = map scale at the end relative to the start (1 = no scale drift).</p>
  <h3>Per sequence</h3>
  {abl_seq}
</section>

<section role="tabpanel" id="panel-method" aria-labelledby="t-method" hidden class="method">
  <div class="bar"><div><h2>Method</h2></div></div>
  <dl>
    <dt>Input</dt><dd>Left colour camera (<code>image_2</code>), every 2nd frame (5 Hz), 154 × 504 px, fp16, RTX 2070 Max-Q (8 GB)</dd>
    <dt>Offline</dt><dd>32-view windows sharing 12 views, 16 solver calls, camera-head poses, joined by the similarity transform of the shared
      cameras; no loop closure</dd>
    <dt>Streaming</dt><dd>Solv3R's L8 setting on the same frames; on-arrival and refined poses</dd>
    <dt>Scoring</dt><dd>One Sim(3) alignment per sequence to the ground truth, for scoring only: <b>the metre scale comes from it</b>. ATE =
      RMSE of camera positions; t<sub>rel</sub>, r<sub>rel</sub> = KITTI devkit drift over 100–800 m; matches <code>evo_ape</code> to 1 µm</dd>
    <dt>Settings</dt><dd>Chosen on a dev clip only (sequence 00, frames 0–299) and frozen before any other run (<code>kitti/PROTOCOL.md</code>)</dd>
  </dl>
  <h3>Limitations</h3>
  <ul>
    <li>{coverage}</li>
    <li>The metre scale comes from aligning to the ground truth; a camera-only system needs another source of scale.</li>
    <li>{sensitivity}</li>
    <li>No loop closure; one laptop GPU; fp16 rather than the bf16 Solv3R was trained in (within 0.3 % of fp32 on the dev clip).</li>
    <li>{viewer_note}</li>
  </ul>
  <h3>Reproduce</h3>
<pre>python kitti/offline.py --kitti KITTI/dataset --seq 04 --out outputs/bench/offline/seq04
python kitti/streaming.py --kitti KITTI/dataset --seq 04 --stride 2 --config L8 --out outputs/bench/stream/seq04
python kitti/benchmark/drift.py --kitti KITTI/dataset --runs outputs/bench/offline --out outputs/bench/drift
python kitti/benchmark/depth_lidar.py --runs outputs/bench/offline --images KITTI/dataset --lidar KITTI_velodyne --out outputs/bench/depth
python kitti/benchmark/build_results_page.py --bench outputs/bench --kitti KITTI/dataset --site site</pre>
</section>

<footer class="page">KITTI (Geiger, Lenz, Urtasun, CVPR 2012), CC BY-NC-SA 3.0 · Solv3R (arXiv:2611.02857), weights for non-commercial
  use · Page built {today}.</footer>
</main>
<script>
(() => {{
  const tabs = [...document.querySelectorAll('[role=tab]')];
  const show = (id, focus) => {{
    const t = tabs.find((b) => b.getAttribute('aria-controls') === 'panel-' + id) || tabs[0];
    tabs.forEach((b) => {{ const on = b === t; b.setAttribute('aria-selected', on); b.tabIndex = on ? 0 : -1;
      document.getElementById(b.getAttribute('aria-controls')).hidden = !on; }});
    if (focus) t.focus();
    return t.getAttribute('aria-controls').slice(6);
  }};
  tabs.forEach((b, i) => {{
    b.addEventListener('click', () => {{ history.replaceState(null, '', '#' + show(b.getAttribute('aria-controls').slice(6))); }});
    b.addEventListener('keydown', (e) => {{
      const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
      if (!d) return;
      const n = tabs[(i + d + tabs.length) % tabs.length];
      history.replaceState(null, '', '#' + show(n.getAttribute('aria-controls').slice(6), true));
    }});
  }});
  const fromHash = () => {{ const [tab, mode] = location.hash.slice(1).split('/'); show(tab || 'overview');
    if (mode) document.querySelector(`#panel-${{tab}} .switch [data-mode="${{mode}}"]`)?.click(); }};
  window.addEventListener('hashchange', fromHash);
  document.querySelectorAll('.switch').forEach((sw) => {{
    const group = document.querySelector(`[data-group="${{sw.dataset.for}}"]`);
    sw.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {{
      sw.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', x === b));
      group.querySelectorAll('.mode').forEach((m) => {{ m.hidden = !m.dataset.show.split(' ').includes(b.dataset.mode); }});
    }}));
  }});
  fromHash();
}})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    # toggles are fixed markup: filled in here so the template stays readable
    PAGE = PAGE.replace("{toggle_pose}", toggle("pose", [("offline", "Offline"), ("streaming", "Streaming"), ("compare", "Compare")], "offline")
                        .replace("{", "{{").replace("}", "}}"))
    PAGE = PAGE.replace("{toggle_drift}", toggle("drift", [("offline", "Offline map"), ("compare", "Offline vs streaming")], "offline")
                        .replace("{", "{{").replace("}", "}}"))
    PAGE = PAGE.replace("{toggle_pub}", toggle("published", [("loopfree", "No loops"), ("all", "All sequences")], "loopfree")
                        .replace("{", "{{").replace("}", "}}"))
    main()
