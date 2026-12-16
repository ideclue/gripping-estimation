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
| CNN baseline | shanel | In progress | Run `02_cnn_force_regression.ipynb` on Colab GPU and record per-axis test MAE. |
| GNN | Unassigned | Not started | Build a graph from reference pin positions once the tracking output is available. |
| Evaluation and explainability | Unassigned | Not started | Define per-axis MAE and the pin-masking comparison before training finishes. |

## Shared Contract

- Use one manifest with stable sample IDs, image paths, force labels and units, recording or trial IDs where available, and split assignments. Split by recording or trial when possible to keep related frames together.
- Key tracking outputs and model predictions by sample ID. Flag tracking failures, report coverage, and compare both models on the same held-out samples.
- Keep decisions, blockers, and handoffs here; keep implementation details with the code.

## Handoff Log

Add the newest entry first. Claim a workstream before editing it, then update its row and leave a handoff when you finish or get blocked.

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
