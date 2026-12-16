"""Turn tracked tactile pins into graphs.

Each pin (marker) on the sensor skin becomes one graph node. Neighbouring pins
are joined by edges from a Delaunay triangulation of the pins' rest
(reference) positions, so the graph follows the physical layout of the skin.

Node features (in this order, see FEATURE_NAMES):
    x_ref, y_ref   rest position of the pin, centred and scaled to the sensor radius
    dx, dy         how far the pin has moved from rest (same scale)
    area_change    relative change in the area of skin "owned" by the pin;
                   > 0 means the skin around the pin is stretched, < 0 compressed.
                   This follows the Voronoi-cell idea of Tac-VGNN (Fan et al., 2023).
                   We approximate each pin's Voronoi cell by its barycentric dual
                   cell (one third of every Delaunay triangle touching the pin),
                   which is always finite, unlike Voronoi cells on the boundary.
    valid          1 if the pin was tracked in this frame, 0 if it was missing.
                   Missing pins are placed at their rest position.

Edges carry no stored features; the model computes relative positions and
relative displacements of neighbouring pins on the fly (see models.py).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay

FEATURE_NAMES = ("x_ref", "y_ref", "dx", "dy", "area_change", "valid")
NUM_FEATURES = len(FEATURE_NAMES)
POS = slice(0, 2)    # x_ref, y_ref
DISP = slice(2, 4)   # dx, dy
AREA = 4             # area_change
VALID = 5            # valid flag


class PinLayout:
    """The fixed geometry of one sensor's pin array at rest.

    Holds the graph edges, the Delaunay triangles used for cell areas, and the
    centre/scale used to normalise positions.
    """

    def __init__(self, ref: np.ndarray, max_edge_factor: float = 2.0):
        ref = np.asarray(ref, dtype=np.float64)
        if ref.ndim != 2 or ref.shape[1] != 2 or not np.isfinite(ref).all():
            raise ValueError("reference pins must be a finite (P, 2) array")
        self.ref = ref
        self.num_pins = len(ref)
        self.center = ref.mean(axis=0)
        self.scale = float(np.linalg.norm(ref - self.center, axis=1).max())
        self.triangles, self.edge_index = _triangulate(ref, max_edge_factor)
        # Incidence matrix (triangles x pins) used to sum triangle areas per pin.
        self._incidence = np.zeros((len(self.triangles), self.num_pins))
        self._incidence[np.arange(len(self.triangles))[:, None], self.triangles] = 1.0
        self.ref_area = self.cell_areas(ref[None])[0]

    def cell_areas(self, pos: np.ndarray) -> np.ndarray:
        """Barycentric dual-cell area of every pin. pos: (N, P, 2) -> (N, P)."""
        a = pos[:, self.triangles[:, 0]]
        b = pos[:, self.triangles[:, 1]]
        c = pos[:, self.triangles[:, 2]]
        ab, ac = b - a, c - a
        tri_area = 0.5 * np.abs(ab[..., 0] * ac[..., 1] - ab[..., 1] * ac[..., 0])
        return tri_area @ self._incidence / 3.0

    def features(self, pins: np.ndarray) -> np.ndarray:
        """Raw (unstandardised) node features for a stack of frames.

        pins: (N, P, 2) tracked pin positions in pixels, NaN where a pin was
        not tracked. Pin j must be the same physical pin as reference pin j.
        Returns float32 array (N, P, NUM_FEATURES).
        """
        pins = np.asarray(pins, dtype=np.float64)
        if pins.ndim == 2:
            pins = pins[None]
        if pins.shape[1:] != (self.num_pins, 2):
            raise ValueError(f"expected pins of shape (N, {self.num_pins}, 2), got {pins.shape}")
        valid = np.isfinite(pins).all(axis=-1)                    # (N, P)
        filled = np.where(valid[..., None], pins, self.ref[None])  # missing -> rest position
        disp = (filled - self.ref[None]) / self.scale
        area = self.cell_areas(filled)
        has_area = self.ref_area > 0
        area_change = np.where(has_area, area / np.where(has_area, self.ref_area, 1.0) - 1.0, 0.0)
        pos = np.broadcast_to((self.ref - self.center) / self.scale, disp.shape)
        feats = np.concatenate(
            [pos, disp, area_change[..., None], valid[..., None].astype(np.float64)], axis=-1
        )
        return feats.astype(np.float32)


def _triangulate(ref: np.ndarray, max_edge_factor: float):
    """Delaunay triangles and undirected edge list of the rest pin layout.

    Triangles with an edge longer than max_edge_factor x the median edge length
    are dropped: they are thin slivers along the boundary of the pin array that
    join pins which are not real neighbours on the skin.
    """
    tri = Delaunay(ref).simplices
    t = len(tri)
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    lengths = np.linalg.norm(ref[edges[:, 0]] - ref[edges[:, 1]], axis=1)
    limit = max_edge_factor * np.median(lengths)
    keep = (lengths.reshape(3, t).T <= limit).all(axis=1)
    tri = tri[keep]
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edge_index = np.concatenate([edges, edges[:, ::-1]]).T.astype(np.int64)  # both directions
    return tri.astype(np.int64), edge_index
