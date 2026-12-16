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

AXIS_NAMES = ["$F_x$", "$F_y$", "$F_z$"]
# Test frames shared with the CNN for side-by-side figures (fixed rule, see status.md).
SHARED_EXAMPLES = "6452,6716,7378,6567,7746"


def batched_forward(model, xs: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Run the model on B copies of one graph with different node features.
    xs: (B, P, F) -> (B, 3) standardised predictions."""
    b, p, f = xs.shape
    ei = torch.cat([edge_index + k * p for k in range(b)], dim=1)
    batch = torch.arange(b).repeat_interleave(p)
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
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps      # midpoint rule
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
    idx = torch.arange(p)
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
    return predict(model, graphs, data, torch.device("cpu"))


def pin_map(ax, ref, values, title, cmap, vmin, vmax, arrows=None):
    sc = ax.scatter(ref[:, 0], ref[:, 1], c=values, cmap=cmap, vmin=vmin, vmax=vmax,
                    s=70, edgecolors="k", linewidths=0.3)
    if arrows is not None:
        ok = np.isfinite(arrows[:, 0])
        ax.quiver(ref[ok, 0], ref[ok, 1], arrows[ok, 0], arrows[ok, 1], color="0.3",
                  angles="xy", scale_units="xy", scale=0.25, width=0.004)
        ax.scatter(ref[~ok, 0], ref[~ok, 1], marker="x", c="k", s=25)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.invert_yaxis()           # image coordinates
    ax.set_xticks([]); ax.set_yticks([])
    return sc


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
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    ckpt = torch.load(args.run_dir / "model.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if cfg.get("features", "full") != "full":
        raise ValueError("explain.py expects a model trained with the full feature set")
    model = PinGNN(cfg["conv"], cfg["hidden"], cfg["layers"], cfg["heads"], cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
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
        a, gap = integrated_gradients(model, g.x, g.edge_index, args.steps)
        ig[n] = (a * y_std).numpy()
        occ[n] = (occlusion(model, g.x, g.edge_index) * y_std).numpy()
        gaps.append((gap * y_std).numpy())
    preds = predict(model, [data.graph(i) for i in idx], data, torch.device("cpu"))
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

    # Figure 1: where the important pins are, on average over the split.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    mean_abs = np.abs(ig).mean(axis=0)
    for k, ax in enumerate(axes):
        sc = pin_map(ax, ref, mean_abs[:, k], f"{AXIS_NAMES[k]}: mean |attribution|", "viridis", 0, mean_abs[:, k].max())
        fig.colorbar(sc, ax=ax, fraction=0.046, label="force units")
    fig.suptitle(f"Average pin importance (Integrated Gradients), GNN {cfg['conv']}, {args.split} split (n={len(idx)})")
    fig.tight_layout(); fig.savefig(out / "pin_importance_map.png", dpi=150); plt.close(fig)

    # Figure 2: single frames: the shared examples, plus this model's best and worst prediction.
    row_of = {i: n for n, i in enumerate(idx)}
    picks = {f"shared_{data.sample_ids[i]}": row_of[i] for i in extra}
    picks["best_prediction"] = int(np.argmin(err.sum(1)))
    picks["worst_prediction"] = int(np.argmax(err.sum(1)))
    f = data.forces[idx]
    for name, n in picks.items():
        i = idx[n]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.9))
        for k, ax in enumerate(axes):
            lim = np.abs(ig[n, :, k]).max() + 1e-12
            sc = pin_map(ax, ref, ig[n, :, k],
                         f"{AXIS_NAMES[k]}: measured {f[n, k]:+.3f}, predicted {preds[n, k]:+.3f}",
                         "coolwarm", -lim, lim, arrows=data.pins[i] - ref)
            fig.colorbar(sc, ax=ax, fraction=0.046, label="attribution (force units)")
        fig.suptitle(f"Sample {data.sample_ids[i]} ({name.replace('_', ' ')}), GNN {cfg['conv']}: red pins push "
                     "the prediction up, blue pins push it down; arrows = pin movement x4, x = missing pin",
                     fontsize=10)
        fig.tight_layout(); fig.savefig(out / f"examples_{name}.png", dpi=150); plt.close(fig)

    # Figure 3: masking experiment (backs up the importance maps).
    pct = 100 * np.asarray(fractions)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(pct, top[:, 0], "o-", label="most important first (IG)")
    ax.plot(pct, low[:, 0], "^-", label="least important first (IG)")
    m, s = rand[:, :, 0].mean(0), rand[:, :, 0].std(0)
    ax.plot(pct, m, "s--", label=f"random (mean of {args.repeats})")
    ax.fill_between(pct, m - s, m + s, alpha=0.2)
    ax.set(xlabel="pins masked (%)", ylabel=f"{args.split} RMSE$_{{all}}$ (force units)",
           title=f"Masking experiment, GNN {cfg['conv']}")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "masking_experiment.png", dpi=150); plt.close(fig)

    # Figure 4: missing-marker robustness (random removal only).
    pct = 100 * np.asarray(rates)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for c, (lab, sty) in enumerate([("overall", "k-"), ("$F_x$", "C0--"), ("$F_y$", "C1--"), ("$F_z$", "C2--")]):
        m, s = robust[:, :, c].mean(0), robust[:, :, c].std(0)
        ax.plot(pct, m, sty, marker="o", ms=3, label=lab)
        ax.fill_between(pct, m - s, m + s, alpha=0.15, color=sty[:-2] if sty != "k-" else "k")
    ax.set(xlabel="markers randomly missing (%)", ylabel=f"{args.split} RMSE (force units)",
           title=f"Robustness to missing markers, GNN {cfg['conv']} ({args.repeats} random draws)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "missing_marker_robustness.png", dpi=150); plt.close(fig)

    print(json.dumps(summary, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
