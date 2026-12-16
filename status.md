# Project Status and Agent Handoffs

## Current Status

- [Download the self-contained preprocessing notebook](01_data_preprocessing.ipynb) for Jupyter or Colab; no standalone scripts are needed. See [the README](README.md) for individual Hugging Face access and setup.
- The preprocessing notebook audits the full ViTacTip subset and exports a shared split, training-only target statistics, and report figures. The CNN notebook is integrated; trained predictions and GNN pin correspondence are still pending.
- Goal: compare a CNN on tactile images with a GNN on tracked pin graphs for predicting `Fx`, `Fy`, and `Fz`, then show which pins influence the GNN predictions.
- Start with the ViTacTip force-regression subset of [TacVerse](https://huggingface.co/datasets/Lan-2025/Tactile). Authenticated range requests worked; the local coursework subset uses GelSight with markers and is not the pilot dataset.
- Scope: lab force estimation for gentler gripping. The data does not establish fruit bruising thresholds.

## Workstreams

| Workstream | Owner | Status | Next action |
| --- | --- | --- | --- |
| Data and marker tracking | Unassigned | In progress | Use the shared manifest; verify pin correspondence on varied-load frames and investigate units, capture groups, and reference-frame availability. |
| CNN baseline | shanel | In progress | Run `02_cnn_force_regression.ipynb` on a Colab GPU, select the checkpoint on validation, and export `cnn_predictions.csv` for shared evaluation. |
| GNN | Amanda Stuart (Person 2), branch `user/amanda-stuart` | Ready for the Colab GPU run | Run `03_gnn_force_estimation.ipynb` (or `00_run_all.ipynb`) on a GPU with `TRAIN = True` to train all six variants, select on validation, export `gnn_predictions.csv` and the pin-importance figures; then commit the final weights. |
| Evaluation and explainability | Unassigned | In progress | Export real CNN/GNN test predictions using the shared CSV contract, run the evaluation notebook, and add pin-importance checks once the GNN is ready. |

## Shared Contract

- First preprocessing milestone: validate image paths and finite force labels, confirm units and capture grouping, then spot-check marker correspondence on a few frames. If capture groups are unavailable, document the limitation and verify the benchmark's ordered split before adopting it.
- Use one manifest with stable sample IDs, image paths, force labels and units, recording or trial IDs where available, and split assignments. Split by recording or trial when possible to keep related frames together.
- Key tracking outputs and model predictions by sample ID. Flag tracking failures, report coverage, and compare both models on the same held-out samples.
- Keep decisions, blockers, and handoffs here; keep implementation details with the code.

## Handoff Log

Add the newest entry first. Claim a workstream before editing it, then update its row and leave a handoff when you finish or get blocked.

- 2026-12-16 / GNN ready for GPU run (Amanda Stuart, Person 2, with Claude Code): merged `main` into `user/amanda-stuart`. `gnn_predictions.csv` now has one row per test `sample_id` in manifest order: `ok` with Fx, Fy, Fz on the original scale, or `failed` (unreadable image, or fewer than 50% of pins matched) with blank predictions and a `failure_reason`. Each graph carries its manifest row through batching, and the order is checked. Verified on real data (passes the evaluation notebook's reader; three deliberately broken frames come out `failed` with no row shift); the real data has 0 failed frames. GNN figures now use the shared report style from `main`. Weights for GAT and GCN are in `gnn_weights/` (so `TRAIN = False` works); the other four variants were not finished on CPU and are left for the GPU run. Pin attribution now uses the GPU when available (CPU results unchanged; GPU path not yet run). Checked that `00_run_all.ipynb`'s cell filtering and setup injection work with the current GNN notebook; its `GNN_REVISION` pin should move to `main` once this branch is merged. Open: confirm force units (notebooks label N; data audit says unverified) and agree shared example IDs for the CNN and GNN figures.

- 2026-12-16 / Integration: combined `users/ideclue` and `user/shanel` on `integration/ideclue-shanel`. The CNN notebook joins the preprocessing notebook, evaluation notebook, and shared prediction export contract. Real prediction exports and GPU validation are still pending.

- 2026-12-16 / GNN evaluation hand-off (Amanda Stuart, Person 2, with Claude Code): `gnn/train.py` now also writes `gnn_predictions.csv` in the shared contract (`prediction_export.md`): one row per manifest test ID, model `gnn`, seed = training seed, original force scale, no labels; validated with the reader code of `04_evaluation_and_report.ipynb` (1,599/1,599 test IDs). Four GNN variants are training on the shared split (gat, gcn, edgeconv, mlp no-message-passing baseline), followed by two feature ablations (no area feature; current positions only, no rest reference); selection on validation only. Pin-importance checks for the Evaluation row are in `gnn/explain.py` (Integrated Gradients, pin masking with most/least-important-first and repeated random masks, separate missing-marker robustness curve). **Proposed shared test examples** for side-by-side CNN/GNN figures (fixed rule, chosen before any results): 6452 strongest press (most negative Fz); 6716 strongest shear (also a likely pin-tracking failure); 7378 median |F|; 6567 light contact (10th percentile |F|); 7746 largest Fx (outside the training Fx range). Each model adds its own best and worst prediction.

- 2026-12-16 / Evaluation: drafted the shared prediction CSV contract and a separate notebook for common-cohort test metrics, coverage, and report figures. Real CNN/GNN prediction exports are still pending.

- 2026-12-16 / GNN pin correspondence (Amanda Stuart, Person 2, with Claude Code): merged `users/ideclue` into `user/amanda-stuart` and added `gnn/track_pins.py`, which gives the shared notebook's marker detections stable pin IDs. It merges duplicate detections, builds a rest layout from the near-zero-force training frames, and matches each frame with one-to-one assignment guided by neighbouring pins. Verified on all 7,996 ViTacTip frames, rebuilt with the notebook's own download and manifest code (same 4,798/1,599/1,599 split and statistics): 127 rest pins; 99.4% mean match rate (98.5% in the top force quartile); pin displacement vs |F| r = 0.93; overlays checked by eye. Limitations: some strong-shear frames have likely mismatches (e.g. sample 736); pins under the contact are often missing. Observations for the data workstream: force returns to ~0 about 136 times (~57 frames apart), which may mark separate presses; consecutive IDs are only loosely related, and the ordered split keeps each split contiguous. Force magnitudes are below 1 (units still unknown). Data stays outside Git. Next: train the GNN.

- 2026-12-16 / GNN (Amanda Stuart, Person 2, with Claude Code): claimed the GNN workstream and added `gnn/` (README.md, pin_graph.py, data.py, models.py, metrics.py, train.py): a Delaunay pin graph with a Tac-VGNN-style cell-area feature, PinGNN (gat/gcn/edgeconv plus an mlp no-graph ablation) and a training/evaluation script with the handbook's RMSE/MAE, timing, plots and a TRAIN = False switch (`--eval-only`). The loader reads the shared `force_manifest.csv` columns directly. Verified: modules import; not yet run on real data, so no results. Because the shared manifest has no pin correspondence or rest frame, the GNN workstream will build it: match each frame's detected markers to a rest layout from the lowest-force frames. Open question for the group: the pin-masking comparison (Evaluation row) overlaps with Person 2's pin-importance task; agree who owns it.

- 2026-12-16 / Data and reporting: moved the workflow into one uploadable notebook and replaced the pilot-range plot with normalized force distributions by train, validation, and test. Added a PDF/PNG/CSV split coverage table and clearer marker examples. Verified the exports against the unchanged manifest: 102 of 1,599 test samples (6.4%) have `Fx` outside the training range. The report artifacts are regenerated by the notebook and are not tracked in Git.

- 2026-12-16 / Data and marker tracking: verified all 7,996 ViTacTip images against the pinned archive and decoded them locally. The full Jupyter run reproduced the manifest (4,798 train / 1,599 val / 1,599 test), computed target scaling on training only, and regenerated the figures. The split follows the released loader's numeric ordering; trial disjointness and force units remain unverified.

- 2026-12-16 / Data and marker tracking: ran `detect_pilot_markers.py` on the 20-image ViTacTip pilot. The QA run produced 133-139 detections per frame, 2,710 coordinate rows, and 20 overlays under `~/Downloads/tacverse-pilot/marker-qa-v2`. Dependencies: OpenCV headless and NumPy (verified with `opencv-python-headless==5.0.0.93`). Detections are per-image pixel positions, not pin IDs or displacements; visual QA found some off-center or extra detections. Next: sample across forces, test correspondence, and resolve metadata gaps before freezing splits.

- 2026-12-16 / Data and marker tracking: downloaded the ViTacTip CSV and 20 images using ZIP range requests. The archive index lists 7,996 images; the CSV has 7,996 rows, no duplicate filenames or non-finite force values, and all 20 local images match a unique row. Markers are visible in three inspected frames; consistent tracking is not verified. The CSV contains no trial or reference-frame fields. Next: test marker detection on the pilot and confirm units, grouping, and reference data before freezing a manifest.

- 2026-12-16 / Data and marker tracking: checked the public TacVerse loader and dataset listing, and confirmed the local coursework sensor is GelSight. The loader expects a per-sensor CSV with `image_name`, `fx`, `fy`, and `fz`. No archive downloaded. Next: obtain access and inspect the actual TacTip metadata and frames.

```text
Date / agent / workstream: 2026-12-16 / shanel / CNN baseline
Done: Built 02_cnn_force_regression.ipynb — self-contained Colab notebook that
rebuilds the shared ViTacTip manifest, fetches the ~220 MB sensor block via
range requests, and trains ResNet-18 (ImageNet init) with the released
benchmark recipe: 224x224 bicubic + ImageNet norm, z-scored targets from
train stats, MSELoss + AdamW(lr=1e-4, wd=1e-4), batch 32, 10 epochs, seed 42.
Saves best-val checkpoint, val+test predictions keyed by sample_id, metrics
JSON, shared_examples.json (low/mid/high-|Fz| test IDs for the GNN to reuse),
and report figures: input pipeline, architecture, training curves,
success/failure gallery, per-axis Grad-CAM, input ablation
(full/crop/112px, selected on val), and predictions-vs-true.
Files or outputs: 02_cnn_force_regression.ipynb (on user/shanel)
Verification: All code cells pass ast.parse; manifest logic run locally
against the pinned revision — splits 4798/1599/1599 and train mean/std match
force_audit.json exactly. Training not yet run (needs GPU).
Decisions or blockers: ResNet-18 ImageNet init to match the released
benchmark baseline; no augmentation to stay comparable with the GNN on
identical rows. Best-val checkpoint restored after fixed 10-epoch run.
Next action: Run on Colab GPU, record per-axis test MAE in supplied scale.
```

```text
Date / agent / workstream:
Done:
Files or outputs:
Verification (command and result, or not run):
Decisions or blockers:
Next action:
```
