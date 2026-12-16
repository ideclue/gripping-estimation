"""Train (or just evaluate) the pin-graph GNN for Fx, Fy, Fz.

Examples (run from the repository root):
    python -m gnn.train --data-dir data/pins --conv gat --out gnn/runs/gat
    python -m gnn.train --data-dir data/pins --out gnn/runs/gat --eval-only   # TRAIN = False

Model selection uses the validation split only; the test split is evaluated
once, at the end, with the best-validation checkpoint.

Outputs in --out:
    model.pt          weights + config + scalers (everything needed for inference)
    history.csv       loss and validation RMSE per epoch
    metrics.json      val/test metrics in newtons, parameter count, timings
    predictions.csv   sample_id, split, true and predicted forces (val + test, for our own figures)
    gnn_predictions.csv  test predictions in the group's shared CSV contract (prediction_export.md),
                      for 04_evaluation_and_report.ipynb
    curves.png, pred_vs_true.png
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from .data import FEATURE_SETS, FORCE_COLS, PinData, load_pin_data
from .metrics import force_metrics
from .models import CONV_TYPES, PinGNN, count_parameters
from .report_style import (AXES, CONV_LABELS, FORCE_UNIT, REPORT_MODELS, REPORT_MUTED, REPORT_SPLITS, export, force_label, header,
                           panel_title, tidy)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, graphs, data: PinData, device, batch_size=256) -> np.ndarray:
    """Predictions on the original force scale (Fx, Fy, Fz order), in the order of `graphs`.

    Every graph carries its manifest row as `idx`; after batching we check that the
    predictions come back for exactly those rows, in order, so a prediction can never
    be attached to the wrong sample_id."""
    model.eval()
    out, rows = [], []
    for b in DataLoader(graphs, batch_size=batch_size, shuffle=False):
        rows.append(b.idx.cpu().numpy())
        b = b.to(device)
        out.append(model(b.x, b.edge_index, b.batch).cpu().numpy())
    if not out:
        return np.zeros((0, 3))
    expected = np.array([int(g.idx) for g in graphs])
    if not np.array_equal(np.concatenate(rows), expected):
        raise RuntimeError("batched predictions are not aligned with their sample rows")
    return np.concatenate(out) * data.y_std + data.y_mean


def train(args, data: PinData, device) -> tuple[PinGNN, pd.DataFrame, float]:
    model = PinGNN(args.conv, args.hidden, args.layers, args.heads, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    train_loader = DataLoader(data.graphs("train"), batch_size=args.batch_size, shuffle=True)
    val_graphs = data.graphs("val")
    val_y = data.forces[data.idx_ok("val")]

    best, best_state, wait, history = np.inf, None, 0, []
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for b in train_loader:
            b = b.to(device)
            loss = torch.nn.functional.mse_loss(model(b.x, b.edge_index, b.batch), b.y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * b.num_graphs
        val_rmse = force_metrics(val_y, predict(model, val_graphs, data, device))["rmse_all"]
        sched.step(val_rmse)
        history.append({"epoch": epoch, "train_mse_std": total / len(train_loader.dataset),
                        "val_rmse_all_N": val_rmse, "lr": opt.param_groups[0]["lr"]})
        if val_rmse < best - 1e-6:
            best, wait = val_rmse, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:4d}  train MSE(std) {history[-1]['train_mse_std']:.4f}  "
                  f"val RMSE_all {val_rmse:.4f}  (best {best:.4f})")
        if wait >= args.patience:
            print(f"early stop at epoch {epoch}")
            break
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), train_time


@torch.no_grad()
def latency_ms(model, data: PinData, idx, device, n=100) -> dict:
    """Per-frame inference latency (batch size 1), separate from graph building."""
    model.eval()
    idx = idx[:n]
    t_feat, t_model = [], []
    for k, i in enumerate(idx):
        t0 = time.perf_counter()
        g = data.graph(i).to(device)
        t1 = time.perf_counter()
        model(g.x, g.edge_index, torch.zeros(g.num_nodes, dtype=torch.long, device=device))
        if device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        if k >= 5:   # skip warm-up
            t_feat.append(t1 - t0)
            t_model.append(t2 - t1)
    return {"graph_build_ms_median": 1e3 * float(np.median(t_feat)),
            "model_ms_median": 1e3 * float(np.median(t_model))}


def export_shared_predictions(data: PinData, pred_by_row: dict, seed: int, path: Path) -> None:
    """Test predictions in the group's shared CSV contract (prediction_export.md).

    One row for EVERY test sample_id of the manifest, in manifest order. Frames whose pin
    tracking failed, or whose prediction is not finite, get status=failed, blank
    predictions and a failure_reason; they are never dropped or filled with zeros.
    Successful rows give pred_fx, pred_fy, pred_fz on the original force scale."""
    rows = []
    for i in data.idx("test"):
        p = pred_by_row.get(i)
        if p is not None and np.isfinite(p).all():
            rows.append((data.sample_ids[i], "test", "gnn", int(seed), "ok", *map(repr, map(float, p)), ""))
        else:
            reason = data.failure[i] or ("non-finite prediction" if p is not None else "no prediction")
            rows.append((data.sample_ids[i], "test", "gnn", int(seed), "failed", "", "", "", reason))
    pd.DataFrame(rows, columns=["sample_id", "split", "model", "seed", "status",
                                "pred_fx", "pred_fy", "pred_fz", "failure_reason"]).to_csv(path, index=False)


def plot_curves(hist: pd.DataFrame, path: Path, conv: str = "") -> None:
    fig, panels = plt.subplots(1, 2, figsize=(9.6, 3.5))
    fig.subplots_adjust(left=.07, right=.98, bottom=.14, top=.72, wspace=.26)
    name = CONV_LABELS.get(conv, conv)
    header(fig, .07, .93, "Training curves", f"GNN ({name}) on ViTacTip pin graphs" if conv else "GNN on ViTacTip pin graphs",
           gap=.08)
    panels[0].plot(hist["epoch"], hist["train_mse_std"], color=REPORT_SPLITS["train"], linewidth=1.8)
    panel_title(panels[0], "Train MSE (standardized)")
    panels[1].plot(hist["epoch"], hist["val_rmse_all_N"], color=REPORT_SPLITS["val"], linewidth=1.8)
    best = hist["val_rmse_all_N"].idxmin()
    panels[1].axvline(hist["epoch"][best], color=REPORT_MUTED, linestyle="--", linewidth=.9,
                      label=f"best epoch {int(hist['epoch'][best])}")
    panels[1].legend(fontsize=8, frameon=False)
    panel_title(panels[1], f"Validation RMSE, all axes ({FORCE_UNIT})")
    for panel in panels:
        panel.set_xlabel("Epoch", fontsize=9)
        tidy(panel)
    export(fig, path)


def plot_pred_vs_true(y, p, path: Path, subtitle: str) -> None:
    fig, panels = plt.subplots(1, 3, figsize=(10.2, 3.6))
    fig.subplots_adjust(left=.07, right=.98, bottom=.13, top=.80, wspace=.28)
    header(fig, .07, .94, "GNN force regression on ViTacTip", subtitle, gap=.055)
    for k, (panel, axis) in enumerate(zip(panels, AXES)):
        t, q = y[:, k], p[:, k]
        panel.scatter(t, q, s=8, alpha=.23, color=REPORT_MODELS["gnn"], edgecolors="none", rasterized=True)
        lo, hi = min(t.min(), q.min()), max(t.max(), q.max())
        pad = (hi - lo) * .04 if hi > lo else .01
        lo, hi = lo - pad, hi + pad
        panel.plot([lo, hi], [lo, hi], "--", color=REPORT_MUTED, linewidth=.9)
        panel.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
        rmse = np.sqrt(np.mean((q - t) ** 2))
        mae = np.mean(np.abs(q - t))
        panel_title(panel, f"{axis.upper()}  MAE {mae:.4f}  RMSE {rmse:.4f}", fontsize=10)
        panel.set_xlabel(force_label("Measured force"), fontsize=9)
        tidy(panel)
    panels[0].set_ylabel(force_label("Predicted force"), fontsize=9)
    export(fig, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("gnn/runs/default"))
    ap.add_argument("--eval-only", action="store_true",
                    help="TRAIN = False: load model.pt from --out and only evaluate")
    ap.add_argument("--conv", choices=CONV_TYPES, default="gat")
    ap.add_argument("--features", choices=FEATURE_SETS, default="full",
                    help="node feature set (ablations); see data.py")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true", help="force CPU even if a GPU is available")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out / "model.pt"

    if args.eval_only:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        data = load_pin_data(args.data_dir, ckpt["feat_scale"], ckpt["y_mean"], ckpt["y_std"],
                             features=cfg.get("features", "full"))
        model = PinGNN(cfg["conv"], cfg["hidden"], cfg["layers"], cfg["heads"], cfg["dropout"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        train_time = ckpt.get("train_time_s")
        if (args.out / "history.csv").is_file():      # submitted training history
            plot_curves(pd.read_csv(args.out / "history.csv"), args.out / "curves.png", cfg["conv"])
        print(f"Loaded {ckpt_path} (conv={cfg['conv']})")
    else:
        data = load_pin_data(args.data_dir, features=args.features)
        print(f"{len(data.sample_ids)} samples | train {len(data.idx('train'))} "
              f"val {len(data.idx('val'))} test {len(data.idx('test'))} | "
              f"{data.layouts[0].num_pins} pins, {data.layouts[0].edge_index.shape[1] // 2} edges | "
              f"device {device}")
        model, hist, train_time = train(args, data, device)
        hist.to_csv(args.out / "history.csv", index=False)
        plot_curves(hist, args.out / "curves.png", args.conv)
        cfg = {k: getattr(args, k) for k in ("conv", "features", "hidden", "layers", "heads", "dropout",
                                             "lr", "weight_decay", "batch_size", "seed")}
        torch.save({"state_dict": model.state_dict(), "config": cfg,
                    "feat_scale": data.feat_scale, "y_mean": data.y_mean, "y_std": data.y_std,
                    "train_time_s": train_time}, ckpt_path)

    # Evaluate on val and test with the best-validation model.
    metrics = {"conv": cfg["conv"], "parameters": count_parameters(model),
               "train_time_s": train_time, "device": str(device),
               "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor() or platform.machine(),
               "config": cfg}
    rows, test_pred = [], {}
    for split in ("val", "test"):
        idx = data.idx_ok(split)                       # successfully tracked frames
        p = predict(model, data.graphs(split), data, device)
        metrics[split] = force_metrics(data.forces[idx], p)
        metrics[split]["tracking_failed_frames"] = int(len(data.idx(split)) - len(idx))
        if split == "test":
            test_pred = dict(zip(idx.tolist(), p))
        rows.append(pd.DataFrame({"sample_id": data.sample_ids[idx], "split": split,
                                  **{c: data.forces[idx, k] for k, c in enumerate(FORCE_COLS)},
                                  **{f"{c}_pred": p[:, k] for k, c in enumerate(FORCE_COLS)}}))
        if split == "test":
            plot_pred_vs_true(data.forces[idx], p, args.out / "pred_vs_true.png",
                              f"{CONV_LABELS.get(cfg['conv'], cfg['conv'])} pin graph, test split ({len(idx):,} images), seed {cfg['seed']}")
    metrics["latency"] = latency_ms(model, data, data.idx_ok("test"), device)
    pd.concat(rows).to_csv(args.out / "predictions.csv", index=False)
    export_shared_predictions(data, test_pred, cfg["seed"], args.out / "gnn_predictions.csv")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    t = metrics["test"]
    print(f"TEST  RMSE x {t['rmse_x']:.3f}  y {t['rmse_y']:.3f}  z {t['rmse_z']:.3f}  "
          f"t {t['rmse_t']:.3f}  all {t['rmse_all']:.3f} | MAE all {t['mae_all']:.3f} | "
          f"{metrics['parameters']} params | {metrics['latency']['model_ms_median']:.2f} ms/frame")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
