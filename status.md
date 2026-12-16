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
| GNN | Unassigned | Not started | Build a graph from reference pin positions once the tracking output is available. |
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
