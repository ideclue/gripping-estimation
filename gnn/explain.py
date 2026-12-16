"""Which pins drive the GNN's force predictions? (node-level explainability)

For a trained run (from train.py) and one split (default: test), computes:

1. Integrated Gradients (Sundararajan et al., 2017) per pin and per force axis.
   Baseline = the same sensor at rest (no displacement, no area change, every pin
   tracked), so an attribution answers: "how much of this predicted force comes
   from this pin having moved?". Attributions are in force units and, per axis,
   add up to prediction(frame) - prediction(rest) (checked and reported).
2. Pin masking (occlusion): replace one pin by a missing pin (rest position,
   valid = 0) and record how much each predicted force component changes.
3. Masking experiment: mask a growing fraction of pins (marked as untracked, then
   the graph features are rebuilt) most-important-first, least-important-first
   (by Integrated Gradients) or at random (several draws), with the same masking
   rule each time. If the attributions are faithful, masking important pins hurts
   far more than random, and least-important-first hurts least.
4. Missing-marker robustness: random masking only, at increasing rates, per axis.
   This is a separate question: does the model tolerate incomplete detections?

Run (from the repository root):
    python -m gnn.explain --run-dir gnn/runs/gat --data-dir <pins folder>

Outputs in <run-dir>/explain/: attributions.npz, explain_summary.json,
pin_importance_map.png, examples_*.png, masking_experiment.png,
missing_marker_robustness.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

from .data import PinData, load_pin_data
from .metrics import force_metrics
from .models import PinGNN
from .train import predict
from .pin_graph import AREA, DISP, VALID
from .report_style import (AXES, AXIS_STYLES, CONV_LABELS, FORCE_UNIT, MAGNITUDE_CMAP, REPORT_INK, REPORT_MUTED,
                           SIGNED_CMAP, export, header, image_panel, panel_title, tidy)

AXIS_NAMES = [a.upper() for a in AXES]
# Test frames shared with the CNN for side-by-side figures (fixed rule, see status.md).
SHARED_EXAMPLES = "6452,6716,7378,6567,7746"
# Set in main(): the GPU when one is available, else the CPU.
DEVICE = torch.device("cpu")


def batched_forward(model, xs: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Run the model on B copies of one graph with different node features.
    xs: (B, P, F) -> (B, 3) standardised predictions."""
    b, p, f = xs.shape
    ei = torch.cat([edge_index + k * p for k in range(b)], dim=1)
    batch = torch.arange(b, device=xs.device).repeat_interleave(p)
    return model(xs.reshape(b * p, f), ei, batch)


def rest_baseline(x: torch.Tensor) -> torch.Tensor:
    base = x.clone()
    base[:, DISP] = 0.0
    base[:, AREA] = 0.0
    base[:, VALID] = 1.0
    return base


def integrated_gradients(model, x, edge_index, steps=32):
    """(P, 3) attribution of each pin to each standardised output, plus the
    completeness gap (sum of attributions minus (f(x) - f(baseline)))."""
    base = rest_baseline(x)
    alphas = (torch.arange(steps, dtype=torch.float32, device=x.device) + 0.5) / steps   # midpoint rule
    xs = (base + alphas[:, None, None] * (x - base)).requires_grad_(True)  # (S, P, F)
    out = batched_forward(model, xs, edge_index)                            # (S, 3)
    attr = []
    for k in range(3):
        (g,) = torch.autograd.grad(out[:, k].sum(), xs, retain_graph=k < 2)
        attr.append(((x - base) * g.mean(dim=0)).sum(dim=-1))              # (P,)
    attr = torch.stack(attr, dim=1).detach()
    with torch.no_grad():
        ends = batched_forward(model, torch.stack([x, base]), edge_index)
    gap = attr.sum(dim=0) - (ends[0] - ends[1])
    return attr, gap


@torch.no_grad()
def occlusion(model, x, edge_index):
    """(P, 3): prediction(frame) - prediction(frame with pin j missing)."""
    p = x.shape[0]
    xs = x.repeat(p, 1, 1)
    idx = torch.arange(p, device=x.device)
    xs[idx, idx, DISP.start] = 0.0
    xs[idx, idx, DISP.start + 1] = 0.0
    xs[idx, idx, AREA] = 0.0
    xs[idx, idx, VALID] = 0.0
    full = batched_forward(model, x[None], edge_index)
    return full - batched_forward(model, xs, edge_index)


def predict_with_removed(model, data: PinData, idx, remove: dict) -> np.ndarray:
    """Predictions (force units) after marking the given pins of each sample as
    untracked; the graph features are rebuilt exactly as for a real missing pin."""
    graphs = []
    for i in idx:
        pins = data.pins[i].copy()
        pins[remove[i]] = np.nan
        graphs.append(data.graph(i, pins))
    return predict(model, graphs, data, DEVICE)


def pin_map(ax, ref, values, title, cmap, vmin, vmax, arrows=None):
    sc = ax.scatter(ref[:, 0], ref[:, 1], c=values, cmap=cmap, vmin=vmin, vmax=vmax,
                    s=62, edgecolors=REPORT_MUTED, linewidths=0.3)
    if arrows is not None:
        ok = np.isfinite(arrows[:, 0])
        ax.quiver(ref[ok, 0], ref[ok, 1], arrows[ok, 0], arrows[ok, 1], color=REPORT_INK,
                  angles="xy", scale_units="xy", scale=0.25, width=0.004)
        ax.scatter(ref[~ok, 0], ref[~ok, 1], marker="x", c=REPORT_INK, s=25, linewidths=1)
    panel_title(ax, title, fontsize=9.5)
    ax.set_aspect("equal")
    ax.invert_yaxis()           # image coordinates
    image_panel(ax)
    return sc


def colorbar(fig, sc, ax):
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=7, colors=REPORT_MUTED)
    cb.outline.set_visible(False)
    return cb


def removal_curve(model, data, idx, order_of, fractions, n_pins):
    """RMSE (overall and per axis) when the first k pins of each sample's order are removed."""
    rows = []
    for frac in fractions:
        k = int(round(frac * n_pins))
        p = predict_with_removed(model, data, idx, {i: order_of(n, i)[:k] for n, i in enumerate(idx)})
        m = force_metrics(data.forces[idx], p)
        rows.append([m["rmse_all"], m["rmse_x"], m["rmse_y"], m["rmse_z"]])
    return np.asarray(rows)                     # (fractions, 4)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--samples", default=SHARED_EXAMPLES,
                    help="comma-separated sample IDs to plot (default: the group's shared test examples)")
    ap.add_argument("--steps", type=int, default=32, help="Integrated Gradients steps")
    ap.add_argument("--repeats", type=int, default=5, help="random masks per removal rate")
    ap.add_argument("--max-samples", type=int, default=None,
                    help="explain only a random subset of the split (faster)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto",
                    help="auto: use the GPU when one is available")
    args = ap.parse_args(argv)

    global DEVICE
    DEVICE = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    print(f"explain device: {DEVICE}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    ckpt = torch.load(args.run_dir / "model.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if cfg.get("features", "full") != "full":
        raise ValueError("explain.py expects a model trained with the full feature set")
    model = PinGNN(cfg["conv"], cfg["hidden"], cfg["layers"], cfg["heads"], cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    data = load_pin_data(args.data_dir, ckpt["feat_scale"], ckpt["y_mean"], ckpt["y_std"])
    if len(data.layouts) != 1:
        raise ValueError("explain.py assumes one shared rest layout")
    ref = data.layouts[0].ref
    n_pins = len(ref)
    out = args.run_dir / "explain"
    out.mkdir(exist_ok=True)
    y_std = torch.as_tensor(data.y_std, dtype=torch.float32)

    idx = data.idx_ok(args.split)          # frames with a usable pin graph
    if args.max_samples and args.max_samples < len(idx):
        idx = np.sort(rng.choice(idx, args.max_samples, replace=False))
    wanted = [s.strip() for s in args.samples.split(",") if s.strip()]
    id_to_row = {s: i for i, s in enumerate(data.sample_ids)}
    extra = [id_to_row[s] for s in wanted if s in id_to_row and data.split[id_to_row[s]] == args.split
             and data.ok[id_to_row[s]]]
    idx = np.unique(np.concatenate([idx, extra])).astype(int)

    ig = np.zeros((len(idx), n_pins, 3))
    occ = np.zeros_like(ig)
    gaps = []
    for n, i in enumerate(idx):
        g = data.graph(i)
        x, ei = g.x.to(DEVICE), g.edge_index.to(DEVICE)
        a, gap = integrated_gradients(model, x, ei, args.steps)
        ig[n] = (a.cpu() * y_std).numpy()
        occ[n] = (occlusion(model, x, ei).cpu() * y_std).numpy()
        gaps.append((gap.cpu() * y_std).numpy())
    preds = predict(model, [data.graph(i) for i in idx], data, DEVICE)
    gaps = np.abs(np.asarray(gaps))
    err = np.abs(preds - data.forces[idx])

    # Agreement between the two attribution methods (per sample, then averaged).
    rho = [[spearmanr(np.abs(ig[n, :, k]), np.abs(occ[n, :, k]))[0] for n in range(len(idx))]
           for k in range(3)]

    # Masking experiment: remove the most important, least important or random pins
    # first (same masking rule each time). Importance = |IG| summed over the 3 axes.
    importance = np.abs(ig).sum(axis=2)
    fractions = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    top = removal_curve(model, data, idx, lambda n, i: np.argsort(-importance[n]), fractions, n_pins)
    low = removal_curve(model, data, idx, lambda n, i: np.argsort(importance[n]), fractions, n_pins)
    rand = np.stack([removal_curve(model, data, idx,
                                   lambda n, i, perm=rng.permuted(np.tile(np.arange(n_pins), (len(idx), 1)), axis=1): perm[n],
                                   fractions, n_pins) for _ in range(args.repeats)])

    # Missing-marker robustness: random removal only, at more rates, per axis.
    rates = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    robust = np.stack([removal_curve(model, data, idx,
                                     lambda n, i, perm=rng.permuted(np.tile(np.arange(n_pins), (len(idx), 1)), axis=1): perm[n],
                                     rates, n_pins) for _ in range(args.repeats)])

    summary = {
        "run": str(args.run_dir), "conv": cfg["conv"], "split": args.split, "samples": len(idx),
        "ig_steps": args.steps, "random_repeats": args.repeats,
        "ig_completeness_abs_gap_median": dict(zip("xyz", np.median(gaps, axis=0).tolist())),
        "mean_abs_prediction_change_vs_rest": dict(zip("xyz", np.abs(ig.sum(axis=1)).mean(axis=0).tolist())),
        "spearman_ig_vs_occlusion_mean": dict(zip("xyz", np.nanmean(rho, axis=1).tolist())),
        "share_of_attribution_in_top10pct_pins":
            dict(zip("xyz", [float(np.mean(np.sort(np.abs(ig[:, :, k]), axis=1)[:, -(n_pins // 10):].sum(1)
                                           / np.maximum(np.abs(ig[:, :, k]).sum(1), 1e-12)))
                             for k in range(3)])),
        "masking": {"fractions": fractions,
                    "rmse_all_most_important_first": top[:, 0].tolist(),
                    "rmse_all_least_important_first": low[:, 0].tolist(),
                    "rmse_all_random_mean": rand[:, :, 0].mean(0).tolist(),
                    "rmse_all_random_std": rand[:, :, 0].std(0).tolist()},
        "missing_marker_robustness": {"rates": rates,
                                      **{f"rmse_{a}_mean": robust[:, :, c].mean(0).tolist()
                                         for c, a in enumerate(["all", "x", "y", "z"])},
                                      "rmse_all_std": robust[:, :, 0].std(0).tolist()},
    }
    (out / "explain_summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(out / "attributions.npz", sample_ids=data.sample_ids[idx], ig=ig.astype(np.float32),
                        occlusion=occ.astype(np.float32), ref_pins=ref, predictions=preds)

    name_conv = CONV_LABELS.get(cfg["conv"], cfg["conv"])
    split_name = {"train": "training", "val": "validation", "test": "test"}[args.split]

    # Figure 1: where the important pins are, on average over the split.
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0))
    fig.subplots_adjust(left=.02, right=.95, bottom=.03, top=.80, wspace=.22)
    header(fig, .02, .95, "GNN pin importance per force axis",
           f"{name_conv}  /  mean |Integrated Gradients| ({FORCE_UNIT}) over {len(idx):,} {split_name} frames, "
           "rest-sensor baseline", gap=.065)
    mean_abs = np.abs(ig).mean(axis=0)
    for k, ax in enumerate(axes):
        sc = pin_map(ax, ref, mean_abs[:, k], f"{AXIS_NAMES[k]} mean |attribution|", MAGNITUDE_CMAP,
                     0, mean_abs[:, k].max())
        colorbar(fig, sc, ax)
    export(fig, out / "pin_importance_map.png")

    # Figure 2: single frames: the shared examples, plus this model's best and worst prediction.
    row_of = {i: n for n, i in enumerate(idx)}
    picks = {f"shared_{data.sample_ids[i]}": row_of[i] for i in extra}
    picks["best_prediction"] = int(np.argmin(err.sum(1)))
    picks["worst_prediction"] = int(np.argmax(err.sum(1)))
    f = data.forces[idx]
    for name, n in picks.items():
        i = idx[n]
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.4))
        fig.subplots_adjust(left=.02, right=.95, bottom=.09, top=.76, wspace=.22)
        label = name.replace("_", " ").replace("shared ", "shared example ")
        header(fig, .02, .95, f"Pin attribution, sample {data.sample_ids[i]}",
               f"{name_conv}  /  {label}  /  attribution ({FORCE_UNIT}): red pins raise the predicted force, "
               "blue pins lower it", gap=.065)
        for k, ax in enumerate(axes):
            lim = np.abs(ig[n, :, k]).max() + 1e-12
            sc = pin_map(ax, ref, ig[n, :, k],
                         f"{AXIS_NAMES[k]}  true {f[n, k]:+.3f}  pred {preds[n, k]:+.3f}",
                         SIGNED_CMAP, -lim, lim, arrows=data.pins[i] - ref)
            colorbar(fig, sc, ax)
        fig.text(.02, .03, "Arrows show pin movement from the rest layout (x4). Crosses mark pins not tracked "
                 "in this frame.", fontsize=9, color=REPORT_MUTED)
        export(fig, out / f"examples_{name}.png")

    # Figure 3: masking experiment (backs up the importance maps).
    pct = 100 * np.asarray(fractions)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    fig.subplots_adjust(left=.13, right=.97, bottom=.13, top=.76)
    header(fig, .13, .93, "Masking experiment",
           f"{name_conv}  /  {split_name} RMSE as pins are marked untracked", gap=.07)
    m, sd = rand[:, :, 0].mean(0), rand[:, :, 0].std(0)
    ax.plot(pct, top[:, 0], "-", marker="o", ms=4, color=AXIS_STYLES["fz"][0], linewidth=1.8,
            label="most important first (IG)")
    ax.plot(pct, low[:, 0], "-", marker="^", ms=4, color=AXIS_STYLES["fx"][0], linewidth=1.8,
            label="least important first (IG)")
    ax.plot(pct, m, "--", marker="s", ms=4, color=AXIS_STYLES["fy"][0], linewidth=1.8,
            label=f"random (mean of {args.repeats})")
    ax.fill_between(pct, m - sd, m + sd, color=AXIS_STYLES["fy"][0], alpha=.15, linewidth=0)
    panel_title(ax, f"RMSE, all axes ({FORCE_UNIT})")
    ax.set_xlabel("Pins masked (%)", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    tidy(ax)
    export(fig, out / "masking_experiment.png")

    # Figure 4: missing-marker robustness (random removal only).
    pct = 100 * np.asarray(rates)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    fig.subplots_adjust(left=.13, right=.97, bottom=.13, top=.76)
    header(fig, .13, .93, "Robustness to missing markers",
           f"{name_conv}  /  random pins marked untracked, {args.repeats} draws per rate", gap=.07)
    curves = [("All axes", REPORT_INK, "-")] + [(a.upper(), *AXIS_STYLES[a]) for a in AXES]
    for c, (lab, color, ls) in enumerate(curves):
        m, sd = robust[:, :, c].mean(0), robust[:, :, c].std(0)
        ax.plot(pct, m, linestyle=ls, marker="o", ms=3, color=color, linewidth=1.8, label=lab)
        ax.fill_between(pct, m - sd, m + sd, color=color, alpha=.12, linewidth=0)
    panel_title(ax, f"{split_name.capitalize()} RMSE ({FORCE_UNIT})")
    ax.set_xlabel("Markers randomly missing (%)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    tidy(ax)
    export(fig, out / "missing_marker_robustness.png")

    print(json.dumps(summary, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
