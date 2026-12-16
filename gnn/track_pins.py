"""Pin correspondence for ViTacTip: give every detected marker a stable pin ID.

The shared preprocessing notebook detects ~135 marker candidates per image, but
as unordered dots. The GNN needs the SAME physical pin in the same slot in every
frame, plus each pin's rest position, so it can compute displacements.

Method:
1. Detect markers in every frame with the shared notebook's detector (copied
   unchanged from 01_data_preprocessing.ipynb, cell "Detect markers").
   Detections closer than ~1/3 pin spacing are merged (one pin found twice).
2. Rest layout: start from the zero-force TRAINING frame and average the matched
   positions over the (near-)zero-force training frames. Pins found in fewer
   than 60% of them are dropped as spurious.
3. Per frame: estimate the overall slide of the skin, then match rest pins to
   detections with an optimal one-to-one assignment (Hungarian algorithm) in
   several passes. After each pass, every pin's expected position is updated
   with the median displacement of its matched neighbours (wider ring if none),
   because the skin deforms smoothly. This copes with pins that move up to about
   half the pin spacing, where plain nearest-neighbour matching swaps pins.
4. Any match far from its expected position, or inconsistent with its neighbours,
   is marked missing (NaN). Missing pins become valid = 0 in the GNN.

Output folder (the format gnn/data.py reads):
    manifest.csv       the shared manifest columns (every row kept), plus per-frame match_rate,
                       n_detections (raw), n_detections_merged, n_rejected_inconsistent,
                       tracking_ok and tracking_failure (reason; failed frames are exported
                       as status=failed, never dropped)
    pins.npz           sample_ids, pins (N, P, 2) with NaN = missing, ref_pins (P, 2)
    tracking_qa.json   match statistics; qa_*.png overlays for visual checking

Run (from the repository root):
    python -m gnn.track_pins --manifest <force_manifest.csv> --data-root <DATA_ROOT> --out <folder>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

AXES = ["fx", "fy", "fz"]
MIN_MATCH_RATE = 0.5   # below this, a frame counts as a tracking failure (status=failed in the export)


def detect_markers(gray):
    """Copied unchanged from 01_data_preprocessing.ipynb (data workstream)."""
    if gray.shape != (480, 640):
        raise ValueError(f'Pilot calibration expects 640x480; got {gray.shape[::-1]}')

    # The pilot sensor has a fixed camera; exclude the housing and crop glare.
    roi = np.zeros_like(gray)
    cv2.ellipse(roi, (354, 258), (116, 110), 0, 0, 360, 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    contrast = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, kernel)
    # Suppress nearby peaks from marker edges and low-contrast housing texture.
    peaks = (contrast == cv2.dilate(contrast, kernel)) & (contrast >= 15) & (roi != 0)
    _, _, _, centers = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
    points = [(float(x), float(y)) for x, y in centers[1:]]
    return sorted(points, key=lambda point: (point[1], point[0]))


def _assign(expected: np.ndarray, det: np.ndarray, gate: float) -> np.ndarray:
    """One-to-one matching of expected pin positions to detections.
    Returns (P, 2) matched detection positions, NaN where no match within gate."""
    out = np.full_like(expected, np.nan)
    if len(det) == 0:
        return out
    cost = np.linalg.norm(expected[:, None] - det[None], axis=-1)
    big = cost > gate
    rows, cols = linear_sum_assignment(np.where(big, 1e6, cost))
    ok = ~big[rows, cols]
    out[rows[ok]] = det[cols[ok]]
    return out


def pin_spacing(points: np.ndarray) -> float:
    """Median distance from each point to its nearest neighbour."""
    return float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))


def merge_close(points: np.ndarray, radius: float) -> np.ndarray:
    """Merge detections closer than `radius` (the detector sometimes finds one pin twice)."""
    if len(points) < 2:
        return points
    pairs = np.array(sorted(cKDTree(points).query_pairs(radius)), dtype=int).reshape(-1, 2)
    if len(pairs) == 0:
        return points
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points),) * 2)
    n, label = connected_components(graph, directed=False)
    out = np.zeros((n, 2))
    np.add.at(out, label, points)
    return out / np.bincount(label, minlength=n)[:, None]


class PinMatcher:
    def __init__(self, ref: np.ndarray, gate: float = 0.45, passes: int = 6,
                 outlier: float = 0.35, merge: float = 0.35):
        self.ref = ref
        self.spacing = pin_spacing(ref)
        tree = cKDTree(ref)
        self.near = tree.query(ref, k=7)[1]                # pin + ~first ring of neighbours
        self.wide = tree.query(ref, k=19)[1]               # pin + ~two rings, used as fallback
        self.gate = gate * self.spacing                    # max distance from expected position
        self.outlier = outlier * self.spacing              # max disagreement with neighbours
        self.merge = merge * self.spacing
        self.passes = passes

    @staticmethod
    def _median_over(disp, nbrs):
        nb = disp[nbrs]                                    # (P, k, 2)
        med = np.full_like(disp, np.nan)
        has = np.isfinite(nb[..., 0]).any(axis=1)
        med[has] = np.nanmedian(nb[has], axis=1)
        return med

    def _local_displacement(self, disp, fallback):
        """Expected displacement of every pin from its matched neighbours:
        nearest ring first, then two rings, then the global shift."""
        med = self._median_over(disp, self.near)
        gap = np.isnan(med[:, 0])
        med[gap] = self._median_over(disp, self.wide)[gap]
        gap = np.isnan(med[:, 0])
        med[gap] = fallback
        return med

    def _global_shift(self, det):
        """Overall slide of the skin (translation only), by iterated nearest neighbours."""
        tree, shift = cKDTree(det), np.zeros(2)
        for _ in range(5):
            d, j = tree.query(self.ref + shift)
            ok = d < self.gate
            if ok.sum() < 5:
                break
            shift = np.median(det[j[ok]] - self.ref[ok], axis=0)
        return shift

    def match(self, det: np.ndarray) -> tuple[np.ndarray, int]:
        """Returns (P, 2) matched positions in rest-pin order (NaN = missing)
        and the number of matches rejected as inconsistent with their neighbours."""
        det = merge_close(det, self.merge)
        if len(det) == 0:
            return np.full_like(self.ref, np.nan), 0
        shift = self._global_shift(det)
        expected = self.ref + shift
        for _ in range(self.passes):
            matched = _assign(expected, det, self.gate)
            expected = self.ref + self._local_displacement(matched - self.ref, shift)
        # Reject matches that disagree with the neighbours' movement (likely swaps).
        disp = matched - self.ref
        med = self._median_over(disp, self.near[:, 1:])    # neighbours only, not the pin itself
        bad = np.isfinite(med[:, 0]) & (np.linalg.norm(disp - med, axis=1) > self.outlier)
        matched[bad] = np.nan
        return matched, int(bad.sum())


def build_reference(dets: list[np.ndarray], forces: np.ndarray, train_idx: np.ndarray,
                    rest_tol: float = 0.005, max_frames: int = 80,
                    min_presence: float = 0.6) -> tuple[np.ndarray, int]:
    """Rest pin layout from (near-)zero-force TRAINING frames.

    Starts from the lowest-force frame's detections (duplicates merged), matches
    every rest frame to it and averages. Pins found in fewer than min_presence
    of the rest frames are dropped as spurious. Returns (ref, frames used)."""
    mag = np.linalg.norm(forces[train_idx], axis=1)
    order = train_idx[np.argsort(mag)]
    rest = order[: max(10, min(max_frames, int((mag < rest_tol).sum())))]
    spacing = pin_spacing(dets[rest[0]])
    ref = merge_close(dets[rest[0]], 0.35 * spacing)
    for _ in range(2):          # refine the template once with the averaged layout
        matcher = PinMatcher(ref)
        stack = np.stack([matcher.match(dets[i])[0] for i in rest])
        present = np.isfinite(stack[..., 0]).mean(axis=0)
        ref = np.nanmean(stack, axis=0)[present >= min_presence]
    return ref, len(rest)


def qa_figure(img_path: Path, ref, pins, title, out: Path):
    from .report_style import REPORT_MUTED, export, header, image_panel
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(6, 6.0))
    fig.subplots_adjust(left=.02, right=.98, bottom=.08, top=.84)
    header(fig, .02, .95, "Pin matching QA", title, gap=.05)
    ax.imshow(img[130:390, 220:490], extent=(220, 490, 390, 130))
    ok = np.isfinite(pins[:, 0])
    d = pins[ok] - ref[ok]
    ax.quiver(ref[ok, 0], ref[ok, 1], d[:, 0], d[:, 1], color="yellow",
              angles="xy", scale_units="xy", scale=0.25, width=0.004)
    ax.scatter(ref[ok, 0], ref[ok, 1], s=6, c="cyan", label="rest position")
    ax.scatter(ref[~ok, 0], ref[~ok, 1], s=30, facecolors="none", edgecolors="red",
               label="unmatched (missing)")
    ax.legend(loc="lower left", fontsize=7, frameon=True)
    image_panel(ax)
    fig.text(.02, .03, "Yellow arrows: displacement from the rest layout (x4).", fontsize=9, color=REPORT_MUTED)
    export(fig, out, pdf=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True, help="shared force_manifest.csv")
    ap.add_argument("--data-root", type=Path, required=True, help="DATA_ROOT from the preprocessing notebook")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.manifest)
    forces = df[AXES].to_numpy(float)
    t0 = time.perf_counter()
    dets, unreadable = [], []
    for p in df["image_path"]:
        gray = cv2.imread(str(args.data_root / p), cv2.IMREAD_GRAYSCALE)
        # A missing, corrupt or wrongly sized image is recorded as a failed frame, not a crash.
        bad = gray is None or gray.shape != (480, 640)
        unreadable.append(bad)
        dets.append(np.zeros((0, 2)) if bad else
                    np.asarray(detect_markers(gray), dtype=np.float64).reshape(-1, 2))
    unreadable = np.asarray(unreadable)
    t_detect = time.perf_counter() - t0

    train_idx = np.flatnonzero((df["split"].to_numpy() == "train") & ~unreadable)
    ref, n_rest = build_reference(dets, forces, train_idx)
    matcher = PinMatcher(ref)
    t0 = time.perf_counter()
    results = [matcher.match(d) for d in dets]
    pins = np.stack([r[0] for r in results])
    rejected = np.array([r[1] for r in results])
    t_match = time.perf_counter() - t0

    valid = np.isfinite(pins[..., 0])
    rate = valid.mean(axis=1)
    failure = np.where(unreadable, "image missing or unreadable",
                       np.where(rate < MIN_MATCH_RATE, f"fewer than {MIN_MATCH_RATE:.0%} of pins matched", ""))
    ok = failure == ""
    disp = np.linalg.norm(pins - ref, axis=-1)
    mag = np.linalg.norm(forces, axis=1)
    qa = {
        "frames": len(df), "pins_in_rest_layout": len(ref),
        "failed_frames": {"total": int((~ok).sum()), "unreadable_image": int(unreadable.sum()),
                          "low_match_rate": int((~ok & ~unreadable).sum()),
                          "by_split": {s: int((~ok & (df["split"] == s).to_numpy()).sum())
                                       for s in ("train", "val", "test")},
                          "rule": f"image unreadable, or fewer than {MIN_MATCH_RATE:.0%} of rest pins matched"},
        "pin_spacing_px": round(matcher.spacing, 2),
        "match_rate_readable_frames": {"mean": float(rate[~unreadable].mean()),
                                       "p5": float(np.percentile(rate[~unreadable], 5)),
                                       "min": float(rate[~unreadable].min())},
        "match_rate_by_force_quartile": [float(rate[(mag >= lo) & (mag <= hi) & ~unreadable].mean())
                                         for lo, hi in zip(np.quantile(mag, [0, .25, .5, .75]),
                                                           np.quantile(mag, [.25, .5, .75, 1]))],
        "detections_per_frame_mean_after_merging_duplicates":
            float(np.mean([len(merge_close(d, matcher.merge)) for d in dets])),
        "rejected_as_inconsistent_per_frame_mean": float(rejected.mean()),
        "pins_missing_in_over_20pct_of_frames": int((valid.mean(axis=0) < 0.8).sum()),
        "displacement_px": {"median": float(np.nanmedian(disp)), "p99": float(np.nanpercentile(disp, 99)),
                            "max": float(np.nanmax(disp))},
        "corr_mean_displacement_vs_force_magnitude":
            float(np.corrcoef(np.nanmean(disp[ok], axis=1), mag[ok])[0, 1]),
        "seconds": {"detect_total": round(t_detect, 1), "match_total": round(t_match, 1)},
        "reference": f"mean matched position over the {n_rest} lowest-|F| training frames "
                     "(|F| < 0.005 where available); pins present in >= 60% of them",
    }

    args.out.mkdir(parents=True, exist_ok=True)
    out_df = df.copy()
    out_df["match_rate"] = rate
    out_df["n_detections"] = [len(d) for d in dets]
    out_df["n_detections_merged"] = [len(merge_close(d, matcher.merge)) for d in dets]
    out_df["n_rejected_inconsistent"] = rejected
    out_df["tracking_ok"] = ok
    out_df["tracking_failure"] = failure
    out_df.to_csv(args.out / "manifest.csv", index=False)
    np.savez_compressed(args.out / "pins.npz", sample_ids=df["sample_id"].astype(str).to_numpy(),
                        pins=pins.astype(np.float32), ref_pins=ref.astype(np.float32))
    (args.out / "tracking_qa.json").write_text(json.dumps(qa, indent=2))
    # Overlays: low, median and highest force, plus the worst-matched frame.
    okr = np.flatnonzero(~unreadable)
    by_mag = okr[np.argsort(mag[okr])]
    picks = {"low_force": by_mag[len(by_mag) // 20], "median_force": by_mag[len(by_mag) // 2],
             "highest_force": by_mag[-1], "worst_match": okr[np.argmin(rate[okr])]}
    for name, i in picks.items():
        f = forces[i]
        qa_figure(args.data_root / df["image_path"][i], ref, pins[i],
                  f"{name}: sample {df['sample_id'][i]}  F=({f[0]:+.3f}, {f[1]:+.3f}, {f[2]:+.3f})  "
                  f"matched {rate[i]:.0%}", args.out / f"qa_{name}.png")
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main()
