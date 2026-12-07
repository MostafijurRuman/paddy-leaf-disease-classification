# Paddy Leaf Disease Classification — Cross-Dataset Evaluation with Grad-CAM

Transfer-learning classification of rice leaf diseases on three public
Bangladeshi datasets, with the emphasis on **generalisation**: a model
trained on one dataset is tested on a completely different dataset.
The thesis is submitted to First Capital University of Bangladesh.

**Author:** Md. Mostafijur Rahman Ruman (ID: 0572320005101009, Batch 28th,
BSc in Computer Science and Engineering, First Capital University of
Bangladesh)
**Supervisor:** Md. Rashed Billah
**Co-supervisor:** Nurunnahar Tisha

## What this repository contains

- `code/train.py` — training and evaluation for MobileNetV2 and
  EfficientNet-B0 (ImageNet-pretrained, transfer learning; two-phase
  training: frozen backbone, then fine-tuning).
- `code/prepare_data.py` — builds the unified six-class dataset index
  (`data/index.csv`) from the three source datasets.
- `code/gradcam.py` — Grad-CAM heatmaps for correct and incorrect
  predictions.
- `code/audit_dataset.py` — verifies that no image in a dataset folder
  is corrupt.
- `results/` — the measured results of every run: per-run metrics
  (JSON), per-epoch history (CSV), per-image test predictions (CSV)
  and training logs, plus `summary.csv` / `summary.json` across runs.

The 64-page thesis paper itself is submitted separately in print and
is not in this repository. The trained checkpoints (`.pt` files) and
the 8.4 GB of images are also not included; both are reproduced with
the commands below.

## Datasets

Three public Bangladeshi collections, unified into six classes —
Healthy, Rice Blast, Brown Spot, Tungro, Leaf Scald, Sheath Blight
(4,203 usable images out of 5,435 verified originals):

| Dataset | Images | Source |
| --- | --- | --- |
| RiceLeafBD | 1,560 | Mendeley, DOI 10.17632/kx9rx8p2mz.1 |
| Dhan-Shomadhan | 1,106 | Mendeley, DOI 10.17632/znsxdctwtt.1 |
| BRRI (original images only) | 2,769 | Mendeley, DOI 10.17632/vwv3nry3wr.1 |

The BRRI *augmented* images were not used: training on augmented
copies of test images would leak information between splits. The
ambiguous 16-image BRRI `Rice` folder was excluded, as was Bacterial
Leaf Blight (present in only one dataset). Place each dataset under
`data/` in class folders as described in `code/prepare_data.py`, then
run it to build `data/index.csv`.

## Results

Combined-dataset test set (631 images, 6 classes):

| Model | Accuracy | Macro F1 | ROC-AUC | Size | Inference |
| --- | --- | --- | --- | --- | --- |
| MobileNetV2 | 81.14% | 81.77% | 97.31% | 9.17 MB | 52.5 ms/image |
| **EfficientNet-B0** | **82.88%** | **82.90%** | **97.52%** | 16.36 MB | 71.1 ms/image |

Cross-dataset evaluation (EfficientNet-B0, the winning model):

| Train → Test | Accuracy | Macro F1 | ROC-AUC |
| --- | --- | --- | --- |
| RiceLeafBD → BRRI | 69.12% | 66.24% | 76.11% |
| BRRI → RiceLeafBD | 64.83% | 60.27% | 65.45% |
| Dhan-Shomadhan → BRRI | 20.13% | 15.66% | 51.61% |

The central finding is the gap itself: a model that scores 100%
validation F1 on its own dataset falls to 69.12% on an unseen one,
and the Dhan-Shomadhan → BRRI run collapses almost to chance
(20.13%, AUC 0.516; 1,240 of 1,356 BRRI images predicted as Tungro),
most likely because Dhan-Shomadhan images are largely shot on white
backgrounds while BRRI images are real field photographs. High
single-dataset accuracy does not imply real-world robustness. All
numbers are reported as measured, including the failures, and every
figure in `results/` is reproducible from the code and data above.
Grad-CAM panels (in the thesis) confirm the model attends to the
lesions on correct predictions.

## Reproduce

```bash
pip install -r requirements.txt
python code/prepare_data.py
python code/train.py --arch efficientnet_b0 --mode combined
python code/train.py --arch efficientnet_b0 --mode cross \
    --source RiceLeafBD --target BRRI
python code/gradcam.py --run-name combined_efficientnet_b0
```

Training uses a stratified 70/15/15 train/validation/test split
(seed 42); the checkpoint with the best validation macro-F1 is the
one evaluated on the test set. Runs are CPU-friendly (the reference
runs used a CPU PyTorch environment).

## Companion web app

A progressive web app (PWA) was built from the winning EfficientNet-B0
model: the checkpoint is exported to ONNX (16.06 MB, with input
normalisation baked into the graph) and runs entirely in the phone
browser via ONNX Runtime Web. A user photographs or uploads a leaf
image and gets the predicted disease (in English and Bengali), the
confidence, and the top-3 probabilities; after the first load the app
also works offline. The ONNX model's predictions matched the PyTorch
model on all 30 held-out test images checked.
