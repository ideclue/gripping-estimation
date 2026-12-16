# ViTacTip force estimation

1. Sign in to your own Hugging Face account and accept the terms on the [TacVerse dataset page](https://huggingface.co/datasets/Lan-2025/Tactile). Create a [read token](https://huggingface.co/settings/tokens). If using a fine-grained token, enable access to public gated repositories you have been granted access to.
2. Open or upload just 01_data_preprocessing.ipynb in Jupyter or Colab. Choose a Python kernel and run all cells. No sibling Python files, Drive mount, or repository checkout is required. Enter the token only in the notebook's hidden prompt if asked. Do not paste it into source, chat, or Git.
3. Keep the printed manifest path and data root for both model notebooks. The notebook exports report-ready PNG/PDF figures and downloads about 220 MB of ViTacTip data on the first full run; it does not fetch the 6.8 GB archive. Setup, pilot and data paths are configurable in the first configuration cell.
4. Colab runtime storage is temporary. Download the generated figures and manifest, or point PILOT and DATA_ROOT at persistent storage before running.

The split follows the public benchmark loader's numeric ordering. Trial disjointness and force units are not verified; pilot marker detections are not tracked pin IDs. Do not commit downloaded images or credentials.

## Shared evaluation

Export CNN and GNN predictions using [the shared CSV contract](prediction_export.md), then open [04_evaluation_and_report.ipynb](04_evaluation_and_report.ipynb) in Jupyter or Colab. It consumes the shared manifest and prediction CSVs; it does not run model training.
