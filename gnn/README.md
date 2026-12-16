# GNN workstream (Person 2: Amanda Stuart)

A graph neural network that predicts contact force (**Fx, Fy, Fz**, in newtons) from tracked
tactile pins. It is half of the group's CNN-vs-GNN comparison. Explainability (which pins
drive each force prediction) is next.

Status: **code written, waiting for the real data.** No results yet. See `status.md`.

## Idea in one paragraph

Each pin on the sensor skin becomes a graph node. Neighbouring pins are joined by edges from a
Delaunay triangulation of their rest positions. Each node's features are its rest position, its
displacement from rest, how much the skin area around it has stretched or compressed, and whether
it was tracked in this frame. The area feature builds on Tac-VGNN's Voronoi features
(Fan et al., 2023, Part B reading list). Message-passing layers let each pin take in information
from its neighbours. The result is pooled over all pins and a small MLP outputs Fx, Fy, Fz.
Tac-VGNN estimated contact *pose*; we estimate contact *force* and add pin-level explanations.

## Data format the code expects (please agree with the data workstream)

One folder containing:

| File | Contents |
| --- | --- |
| `manifest.csv` | One row per frame: `sample_id`, `fx`, `fy`, `fz` (N), `split` (`train`/`val`/`test`), `trial_id` (recommended). Extra columns are ignored. |
| `pins.npz` | `sample_ids` (N,): same IDs as the manifest. `pins` (N, P, 2): pin x, y in pixels, **same pin order in every frame**, `NaN` where a pin was not tracked. `ref_pins`: rest (no-contact) pin positions, either (P, 2) for one shared reference or (N, P, 2) per frame. |

The split should come from the shared manifest so the CNN and GNN use exactly the same test
frames. Split by trial so related frames never land in different splits; the loader warns if
a trial appears in more than one split. Feature and force scaling are fitted on the training
split only.

## Running it

From the repository root (on Colab, first run `!pip install torch_geometric`):

```bash
python -m gnn.train --data-dir <data folder> --conv gat --out gnn/runs/gat
python -m gnn.train --data-dir <data folder> --out gnn/runs/gat --eval-only   # TRAIN = False
```

`--conv` chooses the architecture to compare:

- `gat` (attention)
- `gcn`
- `edgeconv`
- `mlp` (no graph at all; an ablation showing whether neighbour information helps)

Each run writes to `--out`:

| File | Contents |
| --- | --- |
| `model.pt` | Weights, settings and scalers. |
| `metrics.json` | Per-axis RMSE/MAE/R², tangential and overall RMSE, parameters, training time, ms per frame. |
| `predictions.csv` | Predictions by `sample_id`, for the shared CNN-vs-GNN comparison. |
| `curves.png` | Training curves. |
| `pred_vs_true.png` | Predicted-vs-true plots. |

Model selection uses the validation split only; the test split is scored once at the end.

## Files

| File | Purpose |
| --- | --- |
| `pin_graph.py` | Pins to graph: Delaunay edges, cell-area feature, node features. |
| `data.py` | Loads the folder above, builds graphs, fits scalers on train only. |
| `models.py` | The GNN (`PinGNN`). |
| `metrics.py` | RMSE/MAE as defined in the handbook (sec. 3.5). |
| `train.py` | Training, evaluation, timing, plots. |
