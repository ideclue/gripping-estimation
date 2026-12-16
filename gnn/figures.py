"""Report figures for the GNN workstream (see the group's figure plan in status.md).

    python -m gnn.figures coverage     --pins <pins folder> --out <dir>
    python -m gnn.figures construction --pins <pins folder> --data-root <DATA_ROOT> --sample 7378 --out <dir>
    python -m gnn.figures architecture --run-dir gnn/runs/gat --out <dir>
    python -m gnn.figures results      --runs gnn/runs/gat gnn/runs/gcn ... --out <dir>

coverage      detection counts, matched-pin fraction and poor-frame rate across force
              ranges and splits, and whether dropping poor frames changes the force
              distribution (we do not drop them: missing pins are flagged instead).
construction  sensor frame -> candidate detections -> matched pins (displacement from
              the rest layout) -> graph edges, with the node features and edge rule used.
architecture  diagram of the trained network, read from the run's saved config.
results       comparison table (CSV + Markdown) of trained runs; best = lowest validation RMSE.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from .pin_graph import PinLayout
from .report_style import (CONV_LABELS, FORCE_UNIT, REPORT_INK, REPORT_MODELS, REPORT_MUTED, REPORT_SPLITS,
                           SPLIT_NAMES, export, header, image_panel, panel_title, tidy)
from .track_pins import detect_markers

SPLIT_STYLE = {k: (REPORT_SPLITS[k], SPLIT_NAMES[k]) for k in ("train", "val", "test")}
POOR = 0.9   # a frame is "poor" if fewer than 90% of rest pins were matched
CROP = (slice(130, 390), slice(220, 490))   # display crop of the 640x480 ViTacTip frame


def _force_bins(mag, n=5):
    edges = np.quantile(mag, np.linspace(0, 1, n + 1))
    labels = [f"{edges[k]:.2f}-{edges[k + 1]:.2f}" for k in range(n)]
    return np.clip(np.searchsorted(edges, mag, side="right") - 1, 0, n - 1), labels


def coverage(args):
    df = pd.read_csv(args.pins / "manifest.csv")
    need = {"match_rate", "n_detections"}
    if need - set(df.columns):
        raise ValueError(f"{args.pins}/manifest.csv lacks {need - set(df.columns)}; rerun gnn.track_pins")
    F = df[["fx", "fy", "fz"]].to_numpy()
    mag = np.linalg.norm(F, axis=1)
    b, labels = _force_bins(mag)
    df["force_bin"], df["poor"] = b, df["match_rate"] < POOR

    fig, ax = plt.subplots(1, 4, figsize=(15, 4.2))
    fig.subplots_adjust(left=.05, right=.99, bottom=.22, top=.74, wspace=.32)
    header(fig, .05, .95, "Pin-tracking coverage",
           f"ViTacTip  /  {len(df):,} frames by |F| quintile and split  /  poor frames are kept, "
           "with missing pins flagged", gap=.065)
    x = np.arange(len(labels))
    for k, (split, (color, name)) in enumerate(SPLIT_STYLE.items()):
        d = df[df.split == split]
        g = d.groupby("force_bin")
        off = (k - 1) * 0.25
        ax[0].errorbar(x + off, g.n_detections.mean(), g.n_detections.std(), fmt="o", ms=4, color=color,
                       capsize=2, elinewidth=1, label=name)
        ax[1].errorbar(x + off, 100 * g.match_rate.mean(), 100 * g.match_rate.std(), fmt="o", ms=4, color=color,
                       capsize=2, elinewidth=1, label=name)
        ax[2].bar(x + off, 100 * g.poor.mean(), width=0.25, color=color, label=name)
    panel_title(ax[0], "Candidate detections per frame")
    panel_title(ax[1], "Rest pins matched (%)")
    panel_title(ax[2], f"Frames with < {POOR:.0%} matched (%)")
    for a in ax[:3]:
        a.set_xticks(x, labels, rotation=30, fontsize=8)
        a.set_xlabel(f"|F| quintile ({FORCE_UNIT})", fontsize=9)
        tidy(a)
    ax[0].legend(fontsize=8, frameon=False)
    edges = np.histogram_bin_edges(mag, 40)
    ax[3].hist(mag, edges, histtype="step", lw=1.8, color=REPORT_INK, label=f"all frames ({len(df):,})", density=True)
    ax[3].hist(mag[~df.poor], edges, histtype="step", lw=1.5, ls="--", color=REPORT_MODELS["gnn"],
               label=f"without poor frames ({(~df.poor).sum():,})", density=True)
    panel_title(ax[3], "|F| with and without poor frames")
    ax[3].set_xlabel(f"|F| ({FORCE_UNIT})", fontsize=9)
    ax[3].set_ylabel("Density", fontsize=9)
    ax[3].set_ylim(0, ax[3].get_ylim()[1] * 1.25)
    ax[3].legend(fontsize=8, frameon=False, loc="upper right")
    tidy(ax[3])
    args.out.mkdir(parents=True, exist_ok=True)
    export(fig, args.out / "tracking_coverage.png")

    table = (df.groupby(["split", "force_bin"])
               .agg(frames=("sample_id", "size"), detections_mean=("n_detections", "mean"),
                    matched_pct=("match_rate", lambda s: 100 * s.mean()),
                    poor_frame_pct=("poor", lambda s: 100 * s.mean()))
               .reset_index())
    table["force_range"] = [labels[i] for i in table.force_bin]
    table.round(2).to_csv(args.out / "tracking_coverage.csv", index=False)
    print(f"poor frames (<{POOR:.0%} matched): {df.poor.sum()} of {len(df)} ({100 * df.poor.mean():.1f}%)")
    print(f"mean |F| all {mag.mean():.4f} vs without poor frames {mag[~df.poor].mean():.4f}")
    print(f"Saved {args.out / 'tracking_coverage.png'}")


def construction(args):
    df = pd.read_csv(args.pins / "manifest.csv")
    z = np.load(args.pins / "pins.npz", allow_pickle=True)
    ids = z["sample_ids"].astype(str)
    n = int(np.flatnonzero(ids == str(args.sample))[0])
    row = df[df.sample_id.astype(str) == str(args.sample)].iloc[0]
    ref, pins = z["ref_pins"].astype(float), z["pins"][n].astype(float)
    layout = PinLayout(ref)
    img = cv2.imread(str(args.data_root / row.image_path))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[CROP]
    det = np.asarray(detect_markers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
    ext = (CROP[1].start, CROP[1].stop, CROP[0].stop, CROP[0].start)
    ok = np.isfinite(pins[:, 0])

    f = row[["fx", "fy", "fz"]].to_numpy(float)
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.9))
    fig.subplots_adjust(left=.01, right=.99, bottom=.12, top=.76, wspace=.04)
    header(fig, .01, .95, "From sensor frame to pin graph",
           f"ViTacTip sample {args.sample}  /  measured Fx {f[0]:+.3f}, Fy {f[1]:+.3f}, Fz {f[2]:+.3f} {FORCE_UNIT}",
           gap=.06)
    for a in ax:
        a.imshow(rgb, extent=ext)
        image_panel(a)
    panel_title(ax[0], "1  Sensor frame", fontsize=10)
    ax[1].scatter(det[:, 0], det[:, 1], s=45, facecolors="none", edgecolors="lime", lw=1)
    panel_title(ax[1], f"2  Candidate detections ({len(det)})", fontsize=10)
    d = pins - ref
    ax[2].quiver(ref[ok, 0], ref[ok, 1], d[ok, 0], d[ok, 1], color="yellow", angles="xy",
                 scale_units="xy", scale=0.25, width=0.005)
    ax[2].scatter(ref[ok, 0], ref[ok, 1], s=8, c="cyan")
    ax[2].scatter(ref[~ok, 0], ref[~ok, 1], s=40, facecolors="none", edgecolors="red")
    panel_title(ax[2], f"3  Matched pins {ok.sum()}/{len(ref)}", fontsize=10)
    cur = np.where(ok[:, None], pins, ref)
    for s_, t in layout.edge_index.T[layout.edge_index[0] < layout.edge_index[1]]:
        ax[3].plot(cur[[s_, t], 0], cur[[s_, t], 1], color="white", lw=0.6, alpha=0.8)
    ax[3].scatter(cur[ok, 0], cur[ok, 1], s=14, c="cyan", zorder=3)
    ax[3].scatter(cur[~ok, 0], cur[~ok, 1], s=14, c="red", zorder=3)
    panel_title(ax[3], f"4  Graph: {len(ref)} nodes, {layout.edge_index.shape[1] // 2} edges", fontsize=10)
    for a in ax:
        a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3])
    fig.text(.01, .055, "Panel 3: yellow arrows show displacement from the zero-force rest layout (x4); red circles "
             "mark missing pins.  Node features: rest position, displacement, cell-area change, tracked flag.",
             fontsize=9, color=REPORT_MUTED)
    fig.text(.01, .02, "Edges: Delaunay triangulation of the rest layout, fixed for every frame.  Edge features "
             "(computed in the model): relative rest position and relative displacement.",
             fontsize=9, color=REPORT_MUTED)
    args.out.mkdir(parents=True, exist_ok=True)
    export(fig, args.out / f"graph_construction_{args.sample}.png")
    print(f"Saved {args.out / f'graph_construction_{args.sample}.png'}")


CONV_TEXT = {
    "gat": "GATv2 attention, {heads} heads\nedge input: relative rest position\n+ relative displacement",
    "gcn": "GCN (degree-normalised\nneighbour average)",
    "edgeconv": "EdgeConv\nMLP on (own, neighbour - own), max",
    "mlp": "per-pin MLP\n(no message passing)",
}


def architecture(args):
    ckpt_cfg = json.loads((args.run_dir / "metrics.json").read_text())
    cfg, params = ckpt_cfg["config"], ckpt_cfg["parameters"]
    h, L = cfg["hidden"], cfg["layers"]
    boxes = [
        ("Pin graph\n127 nodes x 6 features\n(x, y rest; dx, dy;\narea change; tracked)\nDelaunay edges", "#e8f1f0"),
        (f"Encoder\nLinear 6 -> {h}\n+ ReLU", "#eef2fb"),
        (f"Message passing x {L}\n" + CONV_TEXT[cfg["conv"]].format(heads=cfg["heads"])
         + f"\nLayerNorm, ReLU, dropout {cfg['dropout']},\nresidual", "#fdf1e3"),
        (f"Readout\nmean pool || max pool\n-> {2 * h}", "#eef2fb"),
        (f"Head\nMLP {2 * h} -> {h} -> 3", "#eef2fb"),
        ("Output\nFx, Fy, Fz\n(standardised,\nthen rescaled)", "#e8f1f0"),
    ]
    fig, ax = plt.subplots(figsize=(15, 3.3))
    fig.subplots_adjust(left=.01, right=.99, bottom=.02, top=.74)
    header(fig, .01, .92, "GNN architecture",
           f"{CONV_LABELS.get(cfg['conv'], cfg['conv'])} message passing  /  features: {cfg.get('features', 'full')}  /  "
           f"{params:,} trainable parameters", gap=.1)
    ax.set_xlim(0, len(boxes) * 2.8); ax.set_ylim(0, 3); ax.axis("off")
    for k, (text, color) in enumerate(boxes):
        x0 = 0.15 + k * 2.8
        ax.add_patch(FancyBboxPatch((x0, 0.35), 2.3, 2.3, boxstyle="round,pad=0.05", fc=color, ec="#9aabb2", lw=.8))
        ax.text(x0 + 1.15, 1.5, text, ha="center", va="center", fontsize=8.5, color=REPORT_INK, linespacing=1.35)
        if k < len(boxes) - 1:
            ax.annotate("", (x0 + 2.75, 1.5), (x0 + 2.4, 1.5),
                        arrowprops=dict(arrowstyle="->", lw=1.3, color=REPORT_MUTED))
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"architecture_{cfg['conv']}"
    export(fig, args.out / f"{name}.png")
    print(f"Saved {args.out / (name + '.png')}")


def results(args):
    rows = []
    for run in args.runs:
        m = json.loads((run / "metrics.json").read_text())
        hist = pd.read_csv(run / "history.csv") if (run / "history.csv").exists() else None
        v, t = m["val"], m["test"]
        rows.append({
            "run": run.name, "conv": m["conv"], "features": m["config"].get("features", "full"),
            "parameters": m["parameters"],
            "epochs": int(len(hist)) if hist is not None else None,
            "train_time_min": round(m["train_time_s"] / 60, 1) if m.get("train_time_s") else None,
            "model_ms_per_frame": round(m["latency"]["model_ms_median"], 2),
            "val_rmse_all": v["rmse_all"],
            **{f"test_{k}": t[k] for k in ("rmse_x", "rmse_y", "rmse_z", "rmse_t", "rmse_all",
                                           "mae_all", "r2_x", "r2_y", "r2_z")},
        })
    df = pd.DataFrame(rows).sort_values("val_rmse_all").reset_index(drop=True)
    df.insert(1, "selected_on_val", ["best"] + [""] * (len(df) - 1))
    args.out.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(args.out / "gnn_results.csv", index=False)
    try:
        text = df.round(4).to_markdown(index=False)     # needs the optional 'tabulate' package
    except ImportError:
        text = df.round(4).to_string(index=False)
    (args.out / "gnn_results.md").write_text(text)
    print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("coverage"); p.add_argument("--pins", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.set_defaults(fn=coverage)
    p = sub.add_parser("construction"); p.add_argument("--pins", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True); p.add_argument("--sample", default="7378")
    p.add_argument("--out", type=Path, required=True); p.set_defaults(fn=construction)
    p = sub.add_parser("architecture"); p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.set_defaults(fn=architecture)
    p = sub.add_parser("results"); p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True); p.set_defaults(fn=results)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
