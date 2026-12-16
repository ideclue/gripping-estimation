# Model prediction export

Both model notebooks must use `force_manifest.csv` from `01_data_preprocessing.ipynb` and export predictions after choosing the final checkpoint on validation. Do not regenerate the split. `04_evaluation_and_report.ipynb` reads one or more files per model; the key is `(model, seed, sample_id)`.

```csv
sample_id,split,model,seed,status,pred_fx,pred_fy,pred_fz
6398,test,gnn,42,ok,-0.02,0.03,-0.21
6399,test,gnn,42,failed,,,
```

- Include one row for every test ID in the shared manifest for each model and seed. Optional train and validation rows must still match the manifest, but they are not scored.
- Use `cnn` or `gnn`, an integer seed, and `ok` for three finite predictions on the original scale (N). Undo any training-target standardization before exporting. Do not include ground-truth columns; evaluation joins the manifest.
- Use `failed` with three blank predictions for unavailable predictions. An optional `failure_reason` column can document why. Do not skip failed samples or substitute zero predictions.
- The evaluation compares runs on their common successful test images and reports coverage against the entire test split. Run it after model selection, not to tune the models.

## Paste into a model notebook

Set `MODEL`, `SEED`, and `MANIFEST_PATH`. Build `pred_by_id` from successful test outputs as `{sample_id: (fx, fy, fz)}` using integers from the loader, not batch positions. If you used z-score targets, first apply `prediction_n = prediction_z * train_std + train_mean` in `(fx, fy, fz)` order.

```python
import csv
import math
from pathlib import Path

MODEL = 'cnn'  # or 'gnn'
SEED = 42
MANIFEST_PATH = Path('force_manifest.csv')
OUTPUT = Path(f'{MODEL}_predictions.csv')

with MANIFEST_PATH.open(newline='', encoding='utf-8-sig') as handle:
    test_ids = [int(row['sample_id']) for row in csv.DictReader(handle) if row['split'] == 'test']
if not test_ids or len(set(test_ids)) != len(test_ids):
    raise ValueError('Expected nonempty, unique test IDs in the shared manifest')
if not set(pred_by_id) <= set(test_ids):
    raise ValueError('Found prediction IDs not in the manifest test split')

rows = []
for sample_id in test_ids:
    if sample_id not in pred_by_id:
        rows.append((sample_id, 'test', MODEL, SEED, 'failed', '', '', ''))
        continue
    values = tuple(float(x) for x in pred_by_id[sample_id])
    if len(values) != 3 or not all(math.isfinite(x) for x in values):
        raise ValueError(f'Invalid prediction for sample {sample_id}')
    rows.append((sample_id, 'test', MODEL, SEED, 'ok', *values))

with OUTPUT.open('w', newline='', encoding='utf-8') as handle:
    writer = csv.writer(handle)
    writer.writerow(('sample_id', 'split', 'model', 'seed', 'status', 'pred_fx', 'pred_fy', 'pred_fz'))
    writer.writerows(rows)
print(f'Wrote {len(rows):,} test rows to {OUTPUT}')
```

In `04_evaluation_and_report.ipynb`, set `MANIFEST` and `PREDICTION_FILES` to the exported files. No images, model weights, or Hugging Face login are needed for evaluation.
