"""Load tracked pins + force labels and turn every frame into a PyG graph.

Expected input folder (see README.md for the full contract):
    manifest.csv   one row per sample: sample_id, fx, fy, fz, split (train/val/test),
                   trial_id (optional). Other columns are ignored.
    pins.npz       sample_ids (N,), pins (N, P, 2) pixel positions with NaN for
                   untracked pins, ref_pins (P, 2) or (N, P, 2) rest positions.

All data-dependent scaling (feature scales, force mean/std) is fitted on the
training split only, as the handbook requires.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .pin_graph import AREA, DISP, NUM_FEATURES, POS, PinLayout

FORCE_COLS = ["fx", "fy", "fz"]
# Feature sets for ablations (all keep the same 6 columns so the model is identical):
#   full            rest position, displacement, area change, valid flag
#   no_area         as full, area change set to 0 (tests the Tac-VGNN-style area feature)
#   positions_only  CURRENT pin position + valid flag only: no rest reference, so no
#                   displacement or area change (tests whether the reference layout helps).
#                   Untracked pins still sit at their rest position, flagged valid = 0.
FEATURE_SETS = ("full", "no_area", "positions_only")
SPLITS = ("train", "val", "test")


@dataclass
class PinData:
    """Everything the training and explainability scripts need, aligned by row."""
    sample_ids: np.ndarray            # (N,)
    split: np.ndarray                 # (N,) 'train' / 'val' / 'test'
    trial_ids: np.ndarray | None      # (N,) or None
    forces: np.ndarray                # (N, 3) as supplied (units unconfirmed), original sign convention
    pins: np.ndarray                  # (N, P, 2) raw pixel positions, NaN = missing
    layouts: list[PinLayout]          # one per distinct reference frame
    layout_of: np.ndarray             # (N,) index into layouts
    ok: np.ndarray                    # (N,) False = pin tracking failed (no prediction; exported as failed)
    failure: np.ndarray               # (N,) failure reason, "" when ok
    feat_scale: np.ndarray = field(default=None)   # (F,) divide raw features by this
    y_mean: np.ndarray = field(default=None)       # (3,)
    y_std: np.ndarray = field(default=None)        # (3,)
    features: str = "full"                         # one of FEATURE_SETS

    def idx(self, split: str) -> np.ndarray:
        """All rows of a split, including frames whose pin tracking failed."""
        return np.flatnonzero(self.split == split)

    def idx_ok(self, split: str) -> np.ndarray:
        """Rows of a split that have a usable pin graph (used for training and scoring)."""
        return np.flatnonzero((self.split == split) & self.ok)

    def raw_features(self, i: int, pins: np.ndarray | None = None) -> np.ndarray:
        """Raw features of sample i (optionally with edited pins, e.g. some set to NaN)."""
        layout = self.layouts[self.layout_of[i]]
        return layout.features(self.pins[i] if pins is None else pins)[0]

    def graph(self, i: int, pins: np.ndarray | None = None) -> Data:
        """Standardised PyG graph for sample i."""
        layout = self.layouts[self.layout_of[i]]
        raw = self.raw_features(i, pins)
        if self.features == "positions_only":
            raw[:, POS] = raw[:, POS] + raw[:, DISP]      # current position (same units)
            raw[:, DISP] = 0.0
            raw[:, AREA] = 0.0
        elif self.features == "no_area":
            raw[:, AREA] = 0.0
        x = raw / self.feat_scale
        y = (self.forces[i] - self.y_mean) / self.y_std
        return Data(x=torch.as_tensor(x, dtype=torch.float32),
                    edge_index=torch.as_tensor(layout.edge_index),
                    y=torch.as_tensor(y, dtype=torch.float32)[None],
                    idx=torch.tensor([i]))

    def graphs(self, split: str) -> list[Data]:
        """Graphs of the split's successfully tracked frames (each carries its row as `idx`)."""
        return [self.graph(i) for i in self.idx_ok(split)]


def load_pin_data(data_dir: str | Path, feat_scale=None, y_mean=None, y_std=None,
                  features: str = "full") -> PinData:
    """Load a data folder. Pass the saved scalers when evaluating a trained model."""
    if features not in FEATURE_SETS:
        raise ValueError(f"features must be one of {FEATURE_SETS}")
    data_dir = Path(data_dir)
    df = pd.read_csv(data_dir / "manifest.csv")
    missing = {"sample_id", *FORCE_COLS, "split"} - set(df.columns)
    if missing:
        raise ValueError(f"manifest.csv is missing columns: {sorted(missing)}")
    bad = set(df["split"]) - set(SPLITS)
    if bad:
        raise ValueError(f"unexpected split values {bad}; use train/val/test")

    npz = np.load(data_dir / "pins.npz", allow_pickle=True)
    npz_ids = npz["sample_ids"].astype(str)
    pos = {s: k for k, s in enumerate(npz_ids)}
    absent = [s for s in df["sample_id"].astype(str) if s not in pos]
    if absent:
        raise ValueError(f"{len(absent)} manifest samples have no pins, e.g. {absent[:3]}")
    order = np.array([pos[s] for s in df["sample_id"].astype(str)])
    pins = npz["pins"][order].astype(np.float64)
    ref = npz["ref_pins"].astype(np.float64)

    # One PinLayout per distinct reference frame (often just one for the whole sensor).
    if ref.ndim == 2:
        layouts, layout_of = [PinLayout(ref)], np.zeros(len(df), dtype=int)
    else:
        ref = ref[order]
        keys, layout_of = np.unique(ref.reshape(len(ref), -1), axis=0, return_inverse=True)
        layouts = [PinLayout(k.reshape(-1, 2)) for k in keys]
        layout_of = layout_of.ravel()

    data = PinData(
        sample_ids=df["sample_id"].astype(str).to_numpy(),
        split=df["split"].to_numpy(),
        trial_ids=df["trial_id"].astype(str).to_numpy() if "trial_id" in df else None,
        forces=df[FORCE_COLS].to_numpy(dtype=np.float64),
        pins=pins, layouts=layouts, layout_of=layout_of, features=features,
        ok=(df["tracking_ok"].astype(str).str.lower() == "true").to_numpy()
           if "tracking_ok" in df else np.ones(len(df), dtype=bool),
        failure=df["tracking_failure"].fillna("").astype(str).to_numpy()
                if "tracking_failure" in df else np.full(len(df), "", dtype=object),
    )
    _check_trial_leakage(data)
    if feat_scale is None:
        _fit_scalers(data)
    else:
        data.feat_scale, data.y_mean, data.y_std = (np.asarray(v, dtype=np.float64)
                                                    for v in (feat_scale, y_mean, y_std))
    return data


def _fit_scalers(data: PinData) -> None:
    """Fit feature and target scaling on the training split only.

    Displacement and area features are divided by their training std but NOT
    centred, so a pin at rest keeps features of exactly zero. That makes
    "sensor at rest" a meaningful baseline for the explainability methods.
    """
    tr = data.idx_ok("train")
    if len(tr) == 0:
        raise ValueError("no successfully tracked training samples")
    raw = np.concatenate([data.raw_features(i)[None] for i in tr])     # (n, P, F)
    scale = np.ones(NUM_FEATURES)
    flat = raw.reshape(-1, NUM_FEATURES)
    for col in (DISP.start, DISP.start + 1, AREA):
        scale[col] = max(float(flat[:, col].std()), 1e-8)
    data.feat_scale = scale
    data.y_mean = data.forces[tr].mean(axis=0)
    data.y_std = np.maximum(data.forces[tr].std(axis=0), 1e-8)


def _check_trial_leakage(data: PinData) -> None:
    if data.trial_ids is None:
        return
    per_trial = pd.Series(data.split).groupby(data.trial_ids).nunique()
    leaked = per_trial[per_trial > 1]
    if len(leaked):
        print(f"WARNING: {len(leaked)} trials appear in more than one split "
              f"(e.g. {list(leaked.index[:3])}); related frames may leak between splits.")
