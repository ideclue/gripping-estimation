# GNN workstream (Person 2: Amanda Stuart)

A graph neural network that predicts contact force (**Fx, Fy, Fz**; units as supplied by TacVerse, not yet confirmed) from tracked
tactile pins. It is half of the group's CNN-vs-GNN comparison. Explainability (which pins
drive each force prediction) is next.

Status: **pin matching done on the real ViTacTip data; GNN not trained yet.** See `status.md`.

## Colab notebook (for the submission)

`03_gnn_force_estimation.ipynb` (repository root) is self-contained, like `01_data_preprocessing.ipynb`:
upload just the notebook, run notebook 01 first, then set `MANIFEST_PATH` and `DATA_ROOT`.

| Setting | What happens |
| --- | --- |
| `TRAIN = False` (default) | Loads the submitted weights from `gnn_weights/<run>/model.pt` and evaluates. |
| `TRAIN = True` | Retrains all variants. |

The notebook runs the steps in this order:

1. Pin matching.
2. Train or evaluate every variant.
3. Select on validation and export `gnn_predictions.csv` for `04_evaluation_and_report.ipynb`.

**Shared export (`gnn_predictions.csv`).** One row per test `sample_id` in `force_manifest.csv`, in manifest
order, with `pred_fx, pred_fy, pred_fz` on the original force scale. Each graph carries its manifest row index
through batching, and `predict()` stops with an error if the batch order ever disagrees. A frame whose image is
missing or unreadable, or where fewer than 50% of rest pins are matched, is written as `status=failed` with blank
predictions and a `failure_reason`, never dropped. Failed frames are left out of GNN training, validation and the
GNN's own test metrics. Pass only the selected run's file to `04_evaluation_and_report.ipynb`: every run uses
`model=gnn` and the same seed, so two files would clash.
4. Explainability.
5. Report figures.

The notebook is generated from the `gnn/*.py` files; regenerate it after any code change:

```bash
python -m gnn.build_notebook
```

## Idea in one paragraph

Each pin on the sensor skin becomes a graph node. Neighbouring pins are joined by edges from a
Delaunay triangulation of their rest positions. Each node's features are its rest position, its
displacement from rest, how much the skin area around it has stretched or compressed, and whether
it was tracked in this frame. The area feature builds on Tac-VGNN's Voronoi features
(Fan et al., 2023, Part B reading list). Message-passing layers let each pin take in information
from its neighbours. The result is pooled over all pins and a small MLP outputs Fx, Fy, Fz.
Tac-VGNN estimated contact *pose*; we estimate contact *force* and add pin-level explanations.

## Step 1: pin matching (`track_pins.py`)

The shared preprocessing notebook (`01_data_preprocessing.ipynb`) gives `force_manifest.csv` and the
images, and detects ~135 markers per image as unordered dots. `track_pins.py` gives every marker a
stable pin ID so the GNN can compute displacements:

```bash
python -m gnn.track_pins --manifest <force_manifest.csv> --data-root <DATA_ROOT> --out <pins folder>
```

How it works:

1. Detection uses the shared notebook's detector, copied unchanged. Duplicate detections of one pin are merged.
2. The rest layout is averaged over the near-zero-force *training* frames.
3. Each frame is matched to the rest layout with one-to-one (Hungarian) assignment in several passes,
   guided by the neighbours' movement because the skin deforms smoothly.
4. Matches that disagree with their neighbours are marked missing.

The run writes `tracking_qa.json` (match statistics) and `qa_*.png` overlays for visual checks.

On the full ViTacTip set (7,996 frames, about 1.5 minutes on CPU):

- **Rest layout:** 127 pins, 16.4 px apart.
- **Match rate:** 99.4% of pins matched on average; 98.5% in the highest-force quarter of frames; 5% of frames below 96.9%.
- **Sanity check:** mean pin displacement correlates with force magnitude at r = 0.93.

Known limitations:

- A few strong-shear frames contain likely mismatches (e.g. sample 736).
- Pins directly under the contact are often unmatched, because the object covers them.

## Data format the code expects

One folder containing:

| File | Contents |
| --- | --- |
| `manifest.csv` | One row per frame: `sample_id`, `fx`, `fy`, `fz`, `split` (`train`/`val`/`test`), `trial_id` (recommended). Extra columns are ignored. |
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

## Explainability (`explain.py`)

```bash
python -m gnn.explain --run-dir gnn/runs/gat --data-dir <pins folder>
```

| Method | What it measures |
| --- | --- |
| Integrated Gradients | How much each pin contributes to each predicted force axis, against the sensor at rest. Attributions add up to the predicted change from rest; the script reports the gap. |
| Pin masking | How much the prediction changes when one pin goes missing. |
| Deletion curve | Removes the most important pins first, or random pins. If the attributions are faithful, removing important pins hurts accuracy far more. The random curve also shows robustness to missing markers. |

Outputs go to `<run-dir>/explain/`:

- `pin_importance_map.png`
- `examples_*.png`
- `deletion_curve.png`
- `explain_summary.json`
- `attributions.npz`

## Files

| File | Purpose |
| --- | --- |
| `track_pins.py` | Marker detection to stable pin IDs (pin correspondence) and QA plots. |
| `pin_graph.py` | Pins to graph: Delaunay edges, cell-area feature, node features. |
| `data.py` | Loads the folder above, builds graphs, fits scalers on train only. |
| `models.py` | The GNN (`PinGNN`). |
| `metrics.py` | RMSE/MAE as defined in the handbook (sec. 3.5). |
| `train.py` | Training, evaluation, timing, plots. |
| `figures.py` | Report figures: tracking coverage, graph construction, architecture diagram, results table. |
| `report_style.py` | Shared plot style copied from the group notebooks on `main` (colours, fonts, titles, PNG+PDF at 300 dpi). |
| `build_notebook.py` | Generates `03_gnn_force_estimation.ipynb` from these files. |
| `explain.py` | Pin importance: Integrated Gradients, pin masking, and a faithfulness/robustness (pin deletion) curve. |
