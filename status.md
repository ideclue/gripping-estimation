# Project Status and Agent Handoffs

## Current Status

- Planning only: repository cloned; no data pipeline, models, or evaluation implemented yet.
- Goal: compare a CNN on tactile images with a GNN on tracked pin graphs for predicting `Fx`, `Fy`, and `Fz`, then show which pins influence the GNN predictions.
- Start with one TacVerse force-regression sensor subset. Confirm the sensor, label units, recording IDs, and reference-frame availability before training.
- Scope: lab force estimation for gentler gripping. The data does not establish fruit bruising thresholds.

## Workstreams

| Workstream | Owner | Status | Next action |
| --- | --- | --- | --- |
| Data and marker tracking | Unassigned | Not started | Inspect the data layout and visually verify that pins can be tracked across a few frames. |
| CNN baseline | Unassigned | Not started | Train on raw images once the shared manifest is ready. |
| GNN | Amanda Stuart (Person 2), branch `user/amanda-stuart` | In progress: code written, waiting for data | Train on the real pin data once the tracking output is available (format in `gnn/README.md`); then add pin-importance explanations. |
| Evaluation and explainability | Unassigned | Not started | Define per-axis MAE and the pin-masking comparison before training finishes. |

## Shared Contract

- Use one manifest with stable sample IDs, image paths, force labels and units, recording or trial IDs where available, and split assignments. Split by recording or trial when possible to keep related frames together.
- Key tracking outputs and model predictions by sample ID. Flag tracking failures, report coverage, and compare both models on the same held-out samples.
- Keep decisions, blockers, and handoffs here; keep implementation details with the code.

## Handoff Log

Add the newest entry first. Claim a workstream before editing it, then update its row and leave a handoff when you finish or get blocked.

```text
Date / agent / workstream:
Done:
Files or outputs:
Verification (command and result, or not run):
Decisions or blockers:
Next action:
```

```text
Date / agent / workstream: 2026-12-16 / Amanda Stuart (Person 2), with Claude Code / GNN
Done: Claimed the GNN workstream. Wrote the pin-graph GNN code: Delaunay pin graph with a Tac-VGNN-style cell-area feature, PinGNN model (gat/gcn/edgeconv, plus an mlp no-graph ablation), training/evaluation script with handbook RMSE/MAE, timing, plots and a TRAIN = False switch (--eval-only).
Files or outputs: gnn/ (README.md, pin_graph.py, data.py, models.py, metrics.py, train.py)
Verification: Modules import cleanly. Not yet run on real data, so there are no results.
Decisions or blockers: Blocked on the data. The GNN needs, per frame: sample_id, fx/fy/fz, split, trial_id, tracked pin positions (same pin order every frame, NaN if lost) and rest pin positions; exact format in gnn/README.md. Data workstream, please confirm or tell us the format you will produce. The pin-masking comparison (Evaluation row) overlaps with Person 2's pin-importance task: agree who owns it.
Next action: Train on the real data when it lands; then pin-importance heatmaps (integrated gradients + pin masking).
```
