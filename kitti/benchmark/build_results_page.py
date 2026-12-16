"""Build the site's benchmark page (results.html) from the benchmark outputs. Cells for runs not done yet stay empty.

  python kitti/benchmark/build_results_page.py --bench outputs/bench --kitti ../kitti/dataset --site ../../kitti-solv3r

Reads outputs/bench/{offline,stream}/seqXX/run.json, drift/drift.json, segment_scale/segment_scale.json,
depth/depth.json and the plots; copies the plots to <site>/assets/bench/; writes <site>/results.html.
"""
import argparse
import html
import json
import os
import shutil
import sys
from datetime import date

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from run_kitti import read_kitti_poses  # noqa: E402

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


def table(head, rows, cls="", foot=None, text=()):
    """text: indices of text (left-aligned, proportional font) columns in a numeric table."""
    t = lambda i: ' class="t"' if i in text else ""
    h = "".join(f"<th{t(i)}>{c}</th>" for i, c in enumerate(head))
    b = "".join("<tr>" + "".join(f"<td{t(i)}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    ft = ("<tfoot>" + "".join("<tr>" + "".join(f"<td{t(i)}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in foot)
          + "</tfoot>") if foot else ""
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody>{ft}</table></div>'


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
    n_done = len(done)

    def copy(src, name):
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(assets, name))
            return f"assets/bench/{name}"
        return None

    traj = {s: copy(os.path.join(B, "offline", f"seq{s}", "trajectory.png"), f"traj_{s}.png") for s in SEQS}
    img_drift = copy(os.path.join(B, "drift", "drift_vs_distance.png"), "drift_vs_distance.png")
    img_height = copy(os.path.join(B, "drift", "height_error.png"), "height_error.png")
    img_seg = copy(os.path.join(B, "segment_scale", "segment_scale.png"), "segment_scale.png")
    img_overlay = copy(os.path.join(B, "depth", "overlay_07_000400.png"), "depth_overlay_07.png")

    # ---- main pose table
    rows = []
    for s in SEQS:
        r = off[s]
        sc = r["scores"] if r else {}
        rows.append([f"{s}{'*' if s == '00' else ''}", f(km.get(s)), "yes" if s in LOOPS else "no",
                     str(r["frames"]) if r else "", f(sc.get("ate_m")), f(sc.get("t_rel_percent")),
                     f(sc.get("r_rel_deg_per_100m")), f(r["seconds"], 0) if r else ""])
    m = lambda k: float(np.mean([off[s]["scores"][k] for s in done]))
    foot = [[f"<b>Mean of {n_done} runs</b>", f(sum(km[s] for s in done)) + " total", "", str(sum(off[s]["frames"] for s in done)),
             f"<b>{m('ate_m'):.2f}</b>", f"<b>{m('t_rel_percent'):.2f}</b>", f"<b>{m('r_rel_deg_per_100m'):.2f}</b>",
             f(sum(off[s]["seconds"] for s in done), 0) + " total"]]
    pose_table = table(["Seq", "Length (km)", "Loops?", "Frames solved", "ATE (m)", "t<sub>rel</sub> (%)",
                        "r<sub>rel</sub> (°/100 m)", "GPU time (s)"], rows, "num", foot)

    # ---- comparison with published numbers
    def cmp_rows(seqs):
        out = []
        for s in seqs:
            ours = off[s]["scores"]["ate_m"] if off[s] else None
            out.append([s + (" †" if s in LOOPS else ""), f(ours), f(PUB["VGGT-Long"][s]), f(PUB["VGGT-Motion"][s])])
        return out
    lf = [s for s in LOOP_FREE]
    lf_mean = lambda col: float(np.mean([PUB[col][s] for s in lf]))
    ours_lf = [off[s]["scores"]["ate_m"] for s in lf if off[s]]
    cmp_lf = table(["Seq (no loops)", "Ours: Solv3R, 32-view windows", "VGGT-Long", "VGGT-Motion"], cmp_rows(lf), "num",
                   [["<b>Mean</b>", f(float(np.mean(ours_lf))) if len(ours_lf) == len(lf) else "",
                     f(lf_mean("VGGT-Long")), f(lf_mean("VGGT-Motion"))]])
    cmp_all = table(["Seq", "Ours", "VGGT-Long", "VGGT-Motion"], cmp_rows(SEQS), "num")

    # ---- offline vs streaming
    common = [s for s in SEQS if off[s] and st[s]]
    mean_of = lambda rows_, k: float(np.mean([x[k] for x in rows_])) if rows_ else None
    o = [off[s]["scores"] for s in common]
    ms_off = sum(off[s]["seconds"] for s in common) * 1000 / max(1, sum(off[s]["frames"] for s in common))
    ms_st = sum(st[s]["wall_s"] for s in common) * 1000 / max(1, sum(st[s]["frames_done"] for s in common))
    sr = [st[s]["scores_refined"] for s in common]
    sa = [st[s]["scores_arrival"] for s in common]
    mode_table = table(["Mode", "Sees", "ATE (m)", "t<sub>rel</sub> (%)", "r<sub>rel</sub> (°/100 m)", "ms / frame"], [
        ["<b>Offline windows</b>", "past + future within its 32-view window", f(mean_of(o, "ate_m")), f(mean_of(o, "t_rel_percent")),
         f(mean_of(o, "r_rel_deg_per_100m")), f(ms_off, 0)],
        ["Streaming L8, refined", "past + a little future", f(mean_of(sr, "ate_m")), f(mean_of(sr, "t_rel_percent")),
         f(mean_of(sr, "r_rel_deg_per_100m")), f(ms_st, 0)],
        ["Streaming L8, on arrival", "past only (real time)", f(mean_of(sa, "ate_m")), f(mean_of(sa, "t_rel_percent")),
         f(mean_of(sa, "r_rel_deg_per_100m")), f(ms_st, 0)]], "num", text={1})
    ps_rows = []
    for s in SEQS:
        a_, b_ = off[s], st[s]
        ps_rows.append([s, f(a_["scores"]["t_rel_percent"]) if a_ else "", f(b_["scores_refined"]["t_rel_percent"]) if b_ else "",
                        f(b_["scores_arrival"]["t_rel_percent"]) if b_ else "", f(a_["scores"]["ate_m"]) if a_ else "",
                        f(b_["scores_refined"]["ate_m"]) if b_ else "", f(b_["scores_arrival"]["ate_m"]) if b_ else ""])
    per_seq_mode = table(["Seq", "Offline t<sub>rel</sub>", "Streaming refined", "Streaming on arrival", "Offline ATE",
                          "Streaming refined ATE", "Streaming on arrival ATE"], ps_rows, "num")

    # ---- drift
    d_rows = []
    for s in SEQS:
        x = drift.get(s, {}).get("summary")
        g = seg.get(s)
        d_rows.append([s, f(x["median_window_ate_m"]) if x else "", f(x["D_last"]) if x else "",
                       f(100 * x["join_log_err_mean"], 2, " %") if x else "", f(100 * x["join_log_err_std"], 2, " %") if x else "",
                       (f"{x['join_share_negative']:.0%}" + (" · bias" if x["join_bias_significant"] else "")) if x else "",
                       f(g["offline_seg_log_sd"], 3) if g else "", f(g["stream_seg_log_sd"], 3) if g else "",
                       f(x["height_err_m"]["end"], 1) if x else ""])
    drift_table = table(["Seq", "Within-window ATE, median (m)", "Map scale at end, D", "Scale error per join, mean",
                         "per join, sd", "Joins that shrink", "Segment scale jitter, offline", "… streaming",
                         "Height error at end (m)"], d_rows, "num")

    # ---- depth
    dp_rows = []
    for s in SEQS:
        x = depth.get(s)
        dp_rows.append([s, str(x["frames"]) if x else "", f(x["A"]["abs_rel"], 3) if x else "", f(x["A"]["rmse"]) if x else "",
                        f(x["A"]["d1"], 3) if x else "", f(x["B"]["abs_rel"], 3) if x else "", f(x["B"]["rmse"]) if x else "",
                        f(x["B"]["d1"], 3) if x else ""])
    allf = depth.get("_all_frames")
    dfoot = [[f"<b>All {allf['frames']} frames</b>" if allf else "", "", f"<b>{allf['A']['abs_rel']:.3f}</b>" if allf else "",
              f(allf["A"]["rmse"]) if allf else "", f(allf["A"]["d1"], 3) if allf else "",
              f"<b>{allf['B']['abs_rel']:.3f}</b>" if allf else "", f(allf["B"]["rmse"]) if allf else "",
              f(allf["B"]["d1"], 3) if allf else ""]]
    depth_table = table(["Seq", "Frames", "A: AbsRel", "A: RMSE (m)", "A: δ&lt;1.25", "B: AbsRel", "B: RMSE (m)", "B: δ&lt;1.25"],
                        dp_rows, "num", dfoot)

    # ---- trajectories
    tiles = []
    for s in SEQS:
        if traj[s]:
            sc = off[s]["scores"]
            tiles.append(f'<figure class="tile"><a href="{traj[s]}" target="_blank" rel="noopener"><img loading="lazy" '
                         f'src="{traj[s]}" alt="Sequence {s}: estimated vs ground-truth trajectory"></a><figcaption><b>{s}</b> '
                         f'· {km[s]:.2f} km · t<sub>rel</sub> {sc["t_rel_percent"]:.2f} % · ATE {sc["ate_m"]:.1f} m'
                         f'{" · <a href=\"index.html#seq=" + s + "\">drive it</a>" if s in HOSTED else ""}</figcaption></figure>')
        else:
            tiles.append(f'<figure class="tile empty"><div class="ph">not run yet</div><figcaption><b>{s}</b> · '
                         f'{km.get(s, 0):.2f} km</figcaption></figure>')

    # ---- ablations (planned)
    abl = table(["Variant (one change from the frozen protocol)", "Mean ATE (m)", "Mean t<sub>rel</sub> (%)",
                 "Mean r<sub>rel</sub> (°/100 m)", "Mean map scale drift |ln D|"], [
        ["Frozen protocol (32-view windows, 16 calls, all 12 overlap views in each join)", f(m("ate_m")), f(m("t_rel_percent")),
         f(m("r_rel_deg_per_100m")), f(float(np.mean([abs(np.log(drift[s]["summary"]["D_last"])) for s in done if s in drift])), 3)],
        ["Join fitted on the middle of the overlap only (drop 3 views at each end)", "", "", "", ""],
        ["32 solver calls instead of 16", "", "", "", ""]], "num")
    abl = abl.replace("<table", "<table data-ablation", 1)

    mean_off_t, mean_sr_t = mean_of(o, "t_rel_percent"), mean_of(sr, "t_rel_percent")
    win_med = [drift[s]["summary"]["median_window_ate_m"] for s in done if s in drift]
    rr = [off[s]["scores"]["r_rel_deg_per_100m"] for s in done]
    jm = [abs(100 * drift[s]["summary"]["join_log_err_mean"]) for s in done if s in drift]
    jsd = [100 * drift[s]["summary"]["join_log_err_std"] for s in done if s in drift]
    jit = [seg[s]["stream_seg_log_sd"] / seg[s]["offline_seg_log_sd"] for s in common if s in seg]
    gaps = [st[s]["scores_refined"]["t_rel_percent"] / off[s]["scores"]["t_rel_percent"] for s in common]
    today = date.today().isoformat()
    page = PAGE.format(
        n_done=n_done, done=", ".join(done), missing=", ".join(s for s in SEQS if s not in done) or "none",
        km_done=f"{sum(km[s] for s in done):.1f}", today=today,
        mean_r=f"{m('r_rel_deg_per_100m'):.2f}", mean_t=f"{m('t_rel_percent'):.2f}", mean_ate=f"{m('ate_m'):.1f}",
        win_lo=f"{min(win_med):.2f}", win_hi=f"{max(win_med):.2f}",
        d00=f"{drift['00']['summary']['D_last']:.2f}" if "00" in drift else "–",
        off_t=f"{mean_off_t:.1f}", st_t=f"{mean_sr_t:.1f}", ratio=f"{mean_sr_t / mean_off_t:.1f}",
        speed=f"{ms_st / ms_off:.1f}", common=", ".join(common),
        lf_list=", ".join(lf), lf_ours=f(float(np.mean(ours_lf))) if len(ours_lf) == len(lf) else "–",
        lf_vl=f(lf_mean("VGGT-Long")), lf_vm=f(lf_mean("VGGT-Motion")),
        r_lo=f"{min(rr):.2f}", r_hi=f"{max(rr):.2f}", join_lo=f"{min(jm):.1f}", join_hi=f"{max(jm):.1f}",
        join_sd_lo=f"{min(jsd):.0f}", join_sd_hi=f"{max(jsd):.0f}", jit_med=f"{np.median(jit):.0f}",
        jit_lo=f"{min(jit):.1f}", jit_hi=f"{max(jit):.0f}", gap_lo=f"{min(gaps):.1f}", gap_hi=f"{max(gaps):.1f}",
        depth_a=f"{allf['A']['abs_rel']:.3f}" if allf else "–", depth_b=f"{allf['B']['abs_rel']:.3f}" if allf else "–",
        pose_table=pose_table, cmp_lf=cmp_lf, cmp_all=cmp_all, mode_table=mode_table, per_seq_mode=per_seq_mode,
        drift_table=drift_table, depth_table=depth_table, tiles="".join(tiles), abl=abl,
        img_drift=img_drift or "", img_seg=img_seg or "", img_height=img_height or "", img_overlay=img_overlay or "",
        code="https://github.com/JanakaDilshanSendnayake/kitti-solv3r/tree/benchmark/kitti",
    )
    open(os.path.join(a.site, "results.html"), "w", encoding="utf-8").write(page)
    summary = dict(n_done=n_done, mean_t_rel=m("t_rel_percent"), mean_r_rel=m("r_rel_deg_per_100m"), mean_ate=m("ate_m"),
                   stream_refined_t_rel=mean_sr_t, depth_A_absrel=allf["A"]["abs_rel"] if allf else None)
    json.dump(summary, open(os.path.join(assets, "summary.json"), "w"), indent=1)
    print(f"wrote {os.path.join(a.site, 'results.html')} ({n_done} of 11 sequences) and {len(os.listdir(assets))} files in {assets}")


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Solv3R KITTI benchmark</title>
<meta name="description" content="Monocular Solv3R on KITTI odometry: pose, depth against LiDAR, offline vs streaming, and where the scale drift comes from.">
<link rel="stylesheet" href="assets/viewer.css?v=4">
<style>
html,body{{overflow:auto}}
body{{background:radial-gradient(1200px 600px at 10% -10%,rgba(76,194,255,.10),transparent 60%),var(--bg);min-height:100%}}
.wrap{{max-width:1120px;margin:0 auto;padding:28px 20px 60px}}
nav.top{{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-bottom:22px}}
nav.top a{{color:var(--muted);text-decoration:none;border:1px solid var(--border);border-radius:9px;padding:6px 12px}}
nav.top a:hover{{color:var(--text);border-color:rgba(255,255,255,.25)}}
h1{{font-size:28px;margin:0 0 8px;letter-spacing:-.3px}}
h2{{font-size:19px;margin:44px 0 10px;padding-top:6px;border-top:1px solid var(--border)}}
h3{{font-size:14.5px;margin:22px 0 8px;color:var(--text)}}
p,li{{color:var(--muted);font-size:14px;line-height:1.6;max-width:880px}}
p b,li b{{color:var(--text);font-weight:600}}
.lead{{font-size:15px}}
.box{{background:var(--panel-solid);border:1px solid var(--border);border-radius:12px;padding:14px 18px;margin:16px 0}}
.box dl{{display:grid;grid-template-columns:160px 1fr;gap:6px 16px;margin:0;font-size:13.5px}}
.box dt{{color:var(--faint);text-transform:uppercase;font-size:11px;letter-spacing:.7px;padding-top:2px}}
.box dd{{margin:0;color:var(--text)}}
.find{{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px;margin:18px 0}}
.find div{{background:var(--panel-solid);border:1px solid var(--border);border-radius:12px;padding:14px 16px}}
.find b{{display:block;font-size:22px;font-family:var(--mono);color:var(--accent);margin-bottom:4px;font-variant-numeric:tabular-nums}}
.find span{{color:var(--muted);font-size:13px;line-height:1.5}}
.tw{{overflow-x:auto;margin:10px 0 6px;border:1px solid var(--border);border-radius:10px}}
table{{border-collapse:collapse;width:100%;font-size:13px;min-width:560px}}
th{{text-align:left;color:var(--faint);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.5px;padding:9px 10px;background:rgba(255,255,255,.03);border-bottom:1px solid var(--border)}}
td{{padding:7px 10px;border-bottom:1px solid var(--border);color:var(--text)}}
table.num td:not(:first-child),table.num th:not(:first-child){{text-align:right;font-family:var(--mono);font-variant-numeric:tabular-nums}}
table.num td.t,table.num th.t{{text-align:left;font-family:var(--font);color:var(--muted)}}
table[data-ablation] td:first-child{{max-width:420px}}
tbody tr:hover td{{background:rgba(255,255,255,.025)}}
tfoot td{{border-bottom:0;background:rgba(76,194,255,.05)}}
td:empty::after{{content:"–";color:var(--faint)}}
.note{{font-size:12.5px;color:var(--faint);max-width:880px}}
figure.plot{{margin:14px 0;background:#fff;border-radius:10px;padding:8px;max-width:960px}}
figure.plot img{{width:100%;display:block}}
figure.plot figcaption{{color:#333;font-size:12.5px;padding:6px 4px 2px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}}
.tile{{margin:0;background:var(--panel-solid);border:1px solid var(--border);border-radius:10px;overflow:hidden}}
.tile img{{width:100%;aspect-ratio:1;object-fit:contain;background:#fff;display:block}}
.tile .ph{{aspect-ratio:1;display:grid;place-items:center;color:var(--faint);font-size:13px;background:repeating-linear-gradient(45deg,rgba(255,255,255,.02) 0 10px,transparent 10px 20px)}}
.tile figcaption{{padding:8px 10px;font-size:12px;color:var(--muted)}}
.tile.empty figcaption{{color:var(--faint)}}
details{{margin:10px 0}} summary{{cursor:pointer;color:var(--accent);font-size:13.5px}}
code{{font-family:var(--mono);font-size:12.5px;background:rgba(255,255,255,.06);padding:1px 5px;border-radius:4px}}
pre{{background:var(--panel-solid);border:1px solid var(--border);border-radius:10px;padding:12px 14px;overflow-x:auto;font-size:12.5px;color:var(--text)}}
@media (max-width:640px){{.box dl{{grid-template-columns:1fr}} h1{{font-size:22px}} .wrap{{padding:20px 16px 48px}}}}
</style>
</head>
<body>
<div class="wrap">
<nav class="top"><a href="index.html">← Drive-through viewer</a><a href="{code}" target="_blank" rel="noopener">Benchmark code</a></nav>

<h1>Solv3R on KITTI odometry: benchmark</h1>
<p class="lead">How well does a feed-forward 3D model, <a href="https://github.com/ubc-vision/solv3r" target="_blank" rel="noopener">Solv3R</a>,
track a car and its surroundings from a <b>single colour camera</b>, over whole KITTI drives? Camera pose on
<b>{n_done} of the 11</b> KITTI sequences with ground truth ({done}; {km_done} km), offline vs streaming, depth against LiDAR, and an
analysis of where the error comes from. Empty cells are runs not done yet (sequences {missing}).</p>

<div class="box"><dl>
<dt>Input</dt><dd>Left colour camera (<code>image_2</code>), every 2nd frame (5 Hz), 154 × 504 px, fp16 on an RTX 2070 Max-Q (8 GB)</dd>
<dt>Offline</dt><dd>Solv3R offline in 32-view windows (12 views shared), 16 solver calls, camera-head poses; windows joined by the
similarity transform that best matches their shared cameras; no loop closure</dd>
<dt>Streaming</dt><dd>Solv3R's L8 streaming setting on the same frames: real-time (on arrival) and refined poses</dd>
<dt>Scoring</dt><dd>One Sim(3) alignment per sequence to the KITTI ground truth, used for scoring only. <b>The metre scale comes from
this alignment</b>: a single camera cannot recover absolute scale. ATE = RMSE of camera positions; t<sub>rel</sub>, r<sub>rel</sub> = KITTI
devkit drift over 100–800 m; checked against <code>evo_ape</code> to 1 µm</dd>
<dt>Settings chosen on</dt><dd>A dev clip only (sequence 00, frames 0–299), frozen before any other run: sequence 00 is footnoted</dd>
</dl></div>

<h2>What I found</h2>
<div class="find">
<div><b>{mean_r}°/100 m</b><span>mean rotation drift: rotation stays accurate on every sequence</span></div>
<div><b>{win_lo}–{win_hi} m</b><span>median error inside one 32-view window: each solve is accurate on its own</span></div>
<div><b>{mean_t} %</b><span>mean translation drift: most error is scale, accumulating along the route (the sequence 00 map ends at {d00}× its true size)</span></div>
<div><b>{ratio}× lower</b><span>translation drift offline ({off_t} %) than streaming ({st_t} %), and {speed}× faster per frame</span></div>
</div>
<ul>
<li><b>Rotation is not the problem; scale is.</b> Rotation drift stays between {r_lo} and {r_hi}°/100 m, while translation drift grows
with route length and speed. Depth against LiDAR tells the same story: AbsRel {depth_a} when each frame is scaled on its own, {depth_b} with one scale per sequence.</li>
<li><b>The joins are a stabiliser, not the cause.</b> Each window is accurate, and the joins add on average only {join_lo}–{join_hi} %
of scale error each (spread {join_sd_lo}–{join_sd_hi} % per join), but those errors accumulate, with a sign that depends on the route.
Streaming, which has no joins at all, drifts as much or more: its scale jumps between consecutive 32-frame stretches about {jit_med}× more
than the offline map's (median over sequences; {jit_lo}–{jit_hi}×). So the limit is how consistently the model estimates scale over a long
drive.</li>
<li><b>Offline windows beat streaming on every sequence</b> ({common}): by {gap_lo}× in translation drift on the shortest routes, up to
{gap_hi}× on the highway (01). Streaming's refined poses are no better than its real-time ones.</li>
<li><b>On the four sequences without loops</b> ({lf_list}), the mean ATE is <b>{lf_ours} m</b>, against {lf_vl} m published for
VGGT-Long (with loop closure) and {lf_vm} m for VGGT-Motion. The setups differ (frame rate, chunk size, hardware, precision), so this is
indicative, not a controlled comparison; details below.</li>
</ul>

<h2>Camera pose: all eleven sequences</h2>
{pose_table}
<p class="note">* Sequence 00 frames 0–299 were the dev clip used to choose the settings. Mean over the sequences run so far.</p>

<h3>Trajectories (estimated in blue, ground truth in black)</h3>
<div class="tiles">{tiles}</div>

<h2>Comparison with published numbers</h2>
<p>ATE (m) after one Sim(3) alignment. The fair comparison is on the four sequences <b>without loops</b>, where loop closure cannot help
anyone:</p>
{cmp_lf}
<p class="note">Published numbers: <a href="https://arxiv.org/abs/2612.10353" target="_blank" rel="noopener">Bae et al., “Position Matters in the
Overlap”, arXiv:2612.10353</a>, Table 2. Their VGGT-Long row is their own re-run (chunks of 60 frames, overlap 30, <b>with loop closure</b>,
every frame used, bf16 on an RTX 4090); their VGGT-Motion row is copied from the VGGT-Motion paper (settings not stated). Ours: every 2nd
frame, 32-view windows, no loop closure, fp16 on a laptop GPU.</p>
<details><summary>All eleven sequences (most of the gap on † loop sequences is loop closure, which this pipeline does not have)</summary>
{cmp_all}</details>

<h2>Offline vs streaming</h2>
<p>Same frames and the same camera source (the camera head); means over sequences {common}.</p>
{mode_table}
<details><summary>Per sequence</summary>{per_seq_mode}</details>

<h2>Where the scale drift comes from</h2>
<p>Each window's raw solve is compared with the ground truth on its own (Solv3R with no joins), and the joined map's scale is followed
window by window: <b>D</b> = map units per true metre relative to the start (1 = no drift; 0.5 = the map is half size there). Ground truth is
used for this analysis only.</p>
<figure class="plot"><img loading="lazy" src="{img_drift}" alt="Scale drift D of the joined map against distance, one line per sequence"><figcaption>Scale drift of the joined offline map against distance driven.</figcaption></figure>
{drift_table}
<p class="note">“Scale error per join” is the change in ln D at each join (−1 % ≈ the map shrinks 1 % there); “bias” marks sequences whose
mean is more than two standard errors from 0. “Segment scale jitter” is the standard deviation of the change in ln scale between consecutive
32-frame stretches, measured the same way for both modes.</p>
<figure class="plot"><img loading="lazy" src="{img_seg}" alt="Scale drift on 32-frame segments, offline vs streaming, per sequence"><figcaption>The same scale measure for the offline map (blue) and streaming (orange): streaming has no joins, yet drifts as much and jumps far more.</figcaption></figure>
<figure class="plot"><img loading="lazy" src="{img_height}" alt="Estimated minus true camera height against distance"><figcaption>Height error after the alignment: the estimate drifts vertically as well (the viewer fades distant parts of the route for this reason).</figcaption></figure>

<h2>Depth against LiDAR</h2>
<p>Every 10th frame; Solv3R's depth (z-depth, checked) resized to the original image and compared with the Velodyne scan projected into the
left colour camera (0–80 m, nearest point per pixel, every LiDAR pixel counted). <b>A</b>: each frame scaled by its median (the usual
monocular protocol: shape only). <b>B</b>: one scale per sequence, from the pose alignment (no depth ground truth used): includes the scale drift.</p>
{depth_table}
<figure class="plot"><img loading="lazy" src="{img_overlay}" alt="LiDAR projected on a frame of sequence 07, Solv3R depth, and the error at LiDAR pixels"><figcaption>Check of the projection (sequence 07, frame 400): LiDAR on the image, Solv3R's depth, and the error at LiDAR pixels. The blue edges are LiDAR–camera parallax at object boundaries, kept in the scores.</figcaption></figure>
<p class="note">Not comparable with Eigen-split depth benchmarks (different frames and ground truth).</p>

<h2>Ablations (planned)</h2>
<p>One change at a time from the frozen protocol, to be run once all eleven sequences are in. Bae et al. report that frames near the
boundaries of an overlap align worse and overestimate translation; the first row tests whether that drives the drift here.</p>
{abl}

<h2>Limitations</h2>
<ul>
<li>{n_done} of 11 sequences so far; the means will change when {missing} are added.</li>
<li>The metre scale comes from aligning to the ground truth; a camera-only system would need another source of scale.</li>
<li>Settings were chosen on a 230 m dev clip; on full sequences the per-sequence results are sensitive to them (the 32-call ablation will show how much).</li>
<li>No loop closure; one laptop GPU; fp16 rather than the bf16 Solv3R was trained in (fp16 and fp32 agree within 0.3 % on the dev clip).</li>
<li>The 3D viewer shows six sequences, reconstructed earlier with 32 solver calls (GitHub Pages 1 GB limit); this page's numbers use the frozen 16-call protocol.</li>
</ul>

<h2>Reproduce</h2>
<pre>python kitti/offline_windowed.py --kitti KITTI/dataset --seq 04 --out outputs/bench/offline/seq04
python kitti/run_kitti.py --kitti KITTI/dataset --seq 04 --stride 2 --config L8 --out outputs/bench/stream/seq04
python kitti/benchmark/drift.py --kitti KITTI/dataset --runs outputs/bench/offline --out outputs/bench/drift
python kitti/benchmark/depth_lidar.py --runs outputs/bench/offline --images KITTI/dataset --lidar KITTI_with_velodyne --out outputs/bench/depth</pre>
<p class="note">Protocol: <code>kitti/PROTOCOL.md</code>. Data: KITTI (Geiger, Lenz, Urtasun, CVPR 2012), CC BY-NC-SA 3.0. Model: Solv3R
(arXiv:2611.02857), weights for non-commercial use. Page built {today}.</p>
</div>
</body>
</html>
"""


if __name__ == "__main__":
    main()
