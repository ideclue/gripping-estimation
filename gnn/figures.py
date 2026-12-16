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
from .track_pins import detect_markers

SPLIT_STYLE = {"train": ("#17645d", "Train"), "val": ("#a45c0c", "Validation"), "test": ("#43569a", "Test")}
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

    fig, ax = plt.subplots(1, 4, figsize=(18, 4.3))
    x = np.arange(len(labels))
    for k, (split, (color, name)) in enumerate(SPLIT_STYLE.items()):
        d = df[df.split == split]
        g = d.groupby("force_bin")
        off = (k - 1) * 0.25
        ax[0].errorbar(x + off, g.n_detections.mean(), g.n_detections.std(), fmt="o", color=color, capsize=3, label=name)
        ax[1].errorbar(x + off, 100 * g.match_rate.mean(), 100 * g.match_rate.std(), fmt="o", color=color, capsize=3, label=name)
        ax[2].bar(x + off, 100 * g.poor.mean(), width=0.25, color=color, label=name)
    ax[0].set(ylabel="candidate detections per frame", title="Marker detections")
    ax[1].set(ylabel="rest pins matched (%)", title="Matched-pin fraction")
    ax[2].set(ylabel=f"frames with < {POOR:.0%} matched (%)", title="Poor-frame rate (frames are kept)")
    for a in ax[:3]:
        a.set_xticks(x, labels, rotation=30, fontsize=8)
        a.set_xlabel("|F| quintile (force units)")
        a.grid(axis="y", alpha=0.3)
        a.legend(fontsize=8)
    edges = np.histogram_bin_edges(mag, 40)
    ax[3].hist(mag, edges, histtype="step", lw=1.8, color="k", label=f"all frames ({len(df)})", density=True)
    ax[3].hist(mag[~df.poor], edges, histtype="step", lw=1.5, ls="--", color="C3",
               label=f"without poor frames ({(~df.poor).sum()})", density=True)
    ax[3].set(xlabel="|F| (force units)", ylabel="density", title="Would dropping poor frames bias |F|?")
    ax[3].legend(fontsize=8)
    fig.suptitle("Pin-tracking QA and coverage, ViTacTip (all splits)", fontweight="bold")
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "tracking_coverage.png", dpi=200); fig.savefig(args.out / "tracking_coverage.pdf")
    plt.close(fig)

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

    fig, ax = plt.subplots(1, 4, figsize=(19, 5.3))
    for a in ax:
        a.imshow(rgb, extent=ext)
        a.set_xticks([]); a.set_yticks([])
    ax[0].set_title("1. Sensor frame (as recorded)")
    ax[1].scatter(det[:, 0], det[:, 1], s=45, facecolors="none", edgecolors="lime", lw=1)
    ax[1].set_title(f"2. Candidate marker detections ({len(det)})")
    d = pins - ref
    ax[2].quiver(ref[ok, 0], ref[ok, 1], d[ok, 0], d[ok, 1], color="yellow", angles="xy",
                 scale_units="xy", scale=0.25, width=0.005)
    ax[2].scatter(ref[ok, 0], ref[ok, 1], s=8, c="cyan")
    ax[2].scatter(ref[~ok, 0], ref[~ok, 1], s=40, facecolors="none", edgecolors="red")
    ax[2].set_title(f"3. Matched pins: {ok.sum()}/{len(ref)} (arrows = displacement x4\nfrom the zero-force rest layout; red = missing)")
    cur = np.where(ok[:, None], pins, ref)
    for s, t in layout.edge_index.T[layout.edge_index[0] < layout.edge_index[1]]:
        ax[3].plot(cur[[s, t], 0], cur[[s, t], 1], color="white", lw=0.6, alpha=0.8)
    ax[3].scatter(cur[ok, 0], cur[ok, 1], s=14, c="cyan", zorder=3)
    ax[3].scatter(cur[~ok, 0], cur[~ok, 1], s=14, c="red", zorder=3)
    ax[3].set_title(f"4. Graph: {len(ref)} nodes, {layout.edge_index.shape[1] // 2} edges")
    for a in ax:
        a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3])
    f = row[["fx", "fy", "fz"]].to_numpy(float)
    fig.suptitle(f"From sensor frame to pin graph: sample {args.sample}, measured F = "
                 f"({f[0]:+.3f}, {f[1]:+.3f}, {f[2]:+.3f})", fontweight="bold")
    fig.text(0.5, 0.015,
             "Node features: rest position (x, y), displacement (dx, dy), cell-area change (Tac-VGNN-style), tracked flag.  "
             "Edges: Delaunay triangulation of the rest layout (over-long boundary edges removed); fixed for every frame.  "
             "Edge features (computed in the model): relative rest position and relative displacement of the two pins.",
             ha="center", fontsize=8.5, wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / f"graph_construction_{args.sample}.png", dpi=200)
    fig.savefig(args.out / f"graph_construction_{args.sample}.pdf")
    plt.close(fig)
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
    fig, ax = plt.subplots(figsize=(17, 3.6))
    ax.set_xlim(0, len(boxes) * 2.8); ax.set_ylim(0, 3); ax.axis("off")
    for k, (text, color) in enumerate(boxes):
        x0 = 0.15 + k * 2.8
        ax.add_patch(FancyBboxPatch((x0, 0.35), 2.3, 2.3, boxstyle="round,pad=0.05", fc=color, ec="0.3"))
        ax.text(x0 + 1.15, 1.5, text, ha="center", va="center", fontsize=9)
        if k < len(boxes) - 1:
            ax.annotate("", (x0 + 2.75, 1.5), (x0 + 2.4, 1.5), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_title(f"GNN architecture ({cfg['conv']}, features: {cfg.get('features', 'full')}), "
                 f"{params:,} trainable parameters", fontweight="bold")
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / f"architecture_{cfg['conv']}.png", dpi=200)
    fig.savefig(args.out / f"architecture_{cfg['conv']}.pdf")
    plt.close(fig)
    print(f"Saved {args.out / f'architecture_{cfg['conv']}.png'}")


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
