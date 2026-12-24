# RefraScan Model Pipeline

This guide describes the source-controlled training and evaluation pipeline as
used by [`final-model-experiment-7.ipynb`](../notebooks/final-model-experiment-7.ipynb),
and records how it differs from
[`model-experiment-final.ipynb`](../notebooks/model-experiment-final.ipynb).
Implementation details below are grounded in the `src` modules; run-specific
settings and results are taken from the experiment-7 notebook and
`artifacts/final-model-experiment-7/`.

## Experiment-7 at a glance

Experiment-7 is an image-only comparison of ImageNet-initialized EfficientNetB3,
ResNet50, and DenseNet121. It uses patient-grouped nested cross-validation on
the development partition for model comparison, then evaluates the saved models
on one fixed, patient-disjoint holdout. It does not use age or refractive
measurements as model inputs.

| Setting | Experiment-7 |
|---|---|
| Classes | Emmetropia, Myopia, Hyperopia |
| Encoded labels | Emmetropia = 0, Myopia = 1, Hyperopia = 2 |
| Models | EfficientNetB3 (300×300), ResNet50 (224×224), DenseNet121 (224×224) |
| Model inputs | Fundus image only |
| Image cache | `cache_fov_clahe_300` pre-harmonized PNGs |
| Runtime harmonization option | `none` (the cache is already harmonized) |
| Holdout | 15% patient-grouped split, random state 42 |
| Nested CV | 5 outer folds × 5 inner folds, seeds 42, 43, 44 |
| Batch size | 16 |
| Frozen-backbone training | Up to 30 epochs, Adam, learning rate 1e-4 |
| Fine-tuning | Upper 10 then 30 non-BatchNorm backbone layers; 15 epochs each at 1e-5 |
| Loss | Sparse categorical focal loss, gamma 2, with inner-training class weights |
| Holdout uncertainty | 2,000 patient-cluster bootstrap replicates; 95% percentile intervals |

The notebook currently has `RUN_TRAINING = False`; in that mode it reads the
saved fold results and loads the `.keras` models from the experiment artifact
directory, then performs/exports holdout diagnostics. Set it to `True` to run
the seeded comparison and final-development training cells.

## Dataset preparation

### Input table and image paths

[`src/preprocessing.py`](../src/preprocessing.py) loads the CSV and constructs
image paths from the patient ID and eye side: `RET{ID:03d}OD.jpg` for a right
eye and `RET{ID:03d}OS.jpg` otherwise. It validates required columns before
encoding the target. Patient IDs are the grouping key throughout splitting;
the two eyes may legitimately have different refractive-error classes.

The experiment-7 notebook output reports **1,017 records from 517 patients**,
with no missing IDs, labels, or duplicate rows. The target distribution in that
output is:

| Class | Records |
|---|---:|
| Myopia | 659 |
| Hyperopia | 236 |
| Emmetropia | 122 |

**Image exclusion recorded for this run:** `RET039OD` from PAPILA failed the
fundus-FOV harmonization step and was removed. This is the PAPILA myopic right
eye; the reported 1,017-record total is after that removal. The excluded image
is a data-cleaning exclusion, not an outcome of model training.

Sphere, cylinder, spherical equivalent, and their recognized column aliases
are explicitly treated as target-derived fields and are not model inputs. This
avoids leakage because those measurements determine the refractive-error
classification. Age is available for the earlier ablation, but is not used by
experiment-7.

### Camera/source and harmonization

The repository records this dataset source-to-camera mapping:

| Dataset source | Camera | Nominal FOV |
|---|---|---:|
| AUF-MC | Topcon NW500 | 50% |
| PAPILA | Topcon TRC-NW400 | 30% |

The active experiment-7 notebook maps every row to a precomputed
`cache_fov_clahe_300` PNG. Its preprocessing cell documents this cache as
300×300 FOV-cropped, CLAHE-processed images; `HARMONIZATION = "none"` is passed
to the runtime pipeline so the cached images are not harmonized a second time.
Images are then supplied at each backbone's declared input size.

The reusable image loader in `src/preprocessing.py` also supports:

- `none`: no FOV or illumination processing; preserve aspect ratio and pad.
- `fov`: detect/crop the fundus field, circularly mask it, and standardize it.
- `fov_graham`: FOV processing followed by the Graham-style illumination
  enhancement.
- `fov_clahe`: FOV processing followed by CLAHE on the LAB lightness channel.
- `fov_graham_clahe`: apply both illumination methods after FOV processing.

The FOV routine detects a foreground contour, checks that the detected field is
plausible, crops a centered square around its enclosing circle, and masks the
outside. A failed or implausible detection raises an error rather than silently
passing through a bad image. The PAPILA-specific helper
[`src/source_harmonization_papila.py`](../src/source_harmonization_papila.py)
provides a separate source-ID probe across these harmonization options and a
patient-grouped PAPILA-only classification benchmark. These are exploratory
utilities, not additional steps in experiment-7's main model comparison.

Source and camera are confounded in this dataset: each named source maps to a
single camera. Source-specific scores therefore describe performance on the
two source cohorts; they do not isolate a causal camera effect.

### Target encoding and partitioning

`encode_target` applies one fixed class mapping:

```text
Emmetropia -> 0
Myopia     -> 1
Hyperopia  -> 2
```

`split_holdout_test` creates the holdout before model selection using
`GroupShuffleSplit` on patient ID. In the recorded run, this produced 863
development records from 439 patients and 154 holdout records from 78
patients, with zero patient overlap. The holdout is not used for fitting,
early stopping, or architecture selection.

## Model and training path

### CNN architecture

[`src/models.py`](../src/models.py) builds each CNN with ImageNet weights and
the application classifier removed. The shared image head uses global average
pooling, a 256-unit ReLU dense layer, and dropout. The classifier then uses a
128-unit ReLU layer, dropout, and a three-unit softmax output. The backbones
start frozen.

The builders also retain optional image-plus-metadata and age-only branches
for other experiments. They are disabled in experiment-7 (`use_metadata=False`).
When fine-tuning, `set_fine_tuning` unfreezes only the selected upper
non-BatchNorm backbone layers and leaves BatchNormalization layers frozen.

### Nested cross-validation

[`src/cross_validation.py`](../src/cross_validation.py) runs the comparison
with the following safeguards and steps:

1. Reuse the fixed 15% holdout split (random state 42); only the remaining
   development records enter CV.
2. Make five stratified outer folds grouped by patient. Outer-fold records are
   reserved for scoring and do not drive training or early stopping.
3. Split each outer-training partition into patient-disjoint inner training
   and validation sets using **five-fold `StratifiedGroupKFold`**. Early stopping
   uses only this inner validation set.
4. Fit class weights on the inner-training records only. For any metadata
   experiment, the age scaler is likewise fit on the training partition only.
5. Train a frozen-backbone stage, then fine-tune using the fixed 10-layer and
   30-layer schedule. All three architectures use the same fold seeds,
   epochs, learning rates, batch size, loss, and augmentation policy.
6. Score each outer validation fold once. The generators shuffle/augment
   training data, but validation and holdout generators are deterministic and
   do not augment; each evaluation record is visited once.

Fold randomness is derived from the comparison seed and 1-based fold number
(`seed * 1009 + fold`). The training image augmentation is label-independent:
random rotation, horizontal flip, brightness/contrast variation, and a small
random crop may be applied to training images.

[`src/train.py`](../src/train.py) implements sparse categorical focal loss
with gamma 2 and optional class weights, compiles with Adam, and monitors
validation loss. When validation data is present, early stopping has patience
7 and restores the best weights; a checkpoint saves the best validation-loss
model. Final development-data training does not use the holdout for validation
or early stopping.

### CV comparison results

The saved `nested_cv_summary.csv` reports mean ± standard deviation across the
15 outer-fold results per model (five folds for each of three seeds):

| Model | Macro F1 | Balanced accuracy | Accuracy |
|---|---:|---:|---:|
| DenseNet121 | 0.5356 ± 0.0536 | 0.5930 ± 0.0470 | 0.6839 ± 0.0381 |
| EfficientNetB3 | 0.5486 ± 0.0522 | 0.5996 ± 0.0435 | 0.6922 ± 0.0345 |
| ResNet50 | **0.5644 ± 0.0431** | **0.6058 ± 0.0394** | **0.7051 ± 0.0359** |

ResNet50 has the highest mean for these three reported CV metrics, but the
seed-level paired Wilcoxon comparisons use only three paired seed means. All
Holm-adjusted p-values in `nested_cv_paired_tests.csv` are 1.0; the experiment
does not establish a statistically significant difference between these
backbones.

### Final-development fit and holdout scoring

For training mode, the notebook calls `train_final_on_development` for each
architecture using all development records, with no age features. It trains
for the selected frozen and fine-tuning epochs and saves each final model under
`artifacts/final-model-experiment-7/models/`. This final fit uses no holdout
labels. The holdout is then evaluated once per saved model.

[`src/evaluate.py`](../src/evaluate.py) reports class-wise metrics, confusion
matrices, accuracy, balanced accuracy, macro precision/recall/F1, and
probability-based diagnostics. Experiment-7 additionally scores overall and
separately by source: ROC-AUC and average precision (one-vs-rest), multiclass
Brier score, top-label expected calibration error, calibration curves,
confusion matrices, ROC/PR curve points, and patient-cluster bootstrap
confidence intervals.

The saved holdout diagnostics contain 154 records (78 patients): 76 AUF-MC
records from 38 patients and 78 PAPILA records from 40 patients. Overall
holdout metrics and patient-cluster 95% confidence intervals are:

| Model | Macro F1 (95% CI) | Balanced accuracy (95% CI) | Accuracy (95% CI) |
|---|---:|---:|---:|
| DenseNet121 | 0.5479 (0.4537–0.6383) | 0.5587 (0.4582–0.6583) | 0.6234 (0.5260–0.7171) |
| EfficientNetB3 | **0.6005 (0.5104–0.6826)** | **0.6166 (0.5208–0.7080)** | 0.6688 (0.5752–0.7597) |
| ResNet50 | 0.5352 (0.4568–0.6158) | 0.5842 (0.5197–0.6466) | **0.6948 (0.5974–0.7843)** |

The source-specific macro-F1 and balanced-accuracy point estimates are:

| Model | AUF-MC macro F1 / balanced accuracy | PAPILA macro F1 / balanced accuracy |
|---|---:|---:|
| DenseNet121 | 0.5380 / 0.5365 | 0.2778 / 0.3385 |
| EfficientNetB3 | **0.6737 / 0.6198** | 0.3722 / 0.4130 |
| ResNet50 | 0.5682 / 0.5781 | **0.3949 / 0.4412** |

These are final holdout results, not CV estimates. They should be reported as
the final evaluation, not used to retune a model or select a winner. In
particular, the leading model differs by metric: ResNet50 leads on holdout
accuracy, while EfficientNetB3 leads on macro F1 and balanced accuracy
overall. The large source-level difference is important context for the
aggregate scores.

## What changed from `model-experiment-final` to experiment-7

The earlier notebook is a single-selected-architecture workflow: it selects
ResNet50 after a prior image-only comparison, runs 10-fold CV for the chosen
architecture, tests an image-plus-age ablation, trains a final model with
`USE_AGE = True`, evaluates the holdout, and exports a model plus age scaler.
It uses the same broad development/holdout separation, but its final
configuration includes age.

Experiment-7 changes the question and makes the architecture comparison itself
the main experiment:

| Area | Earlier `model-experiment-final` | Experiment-7 |
|---|---|---|
| Model comparison | One already-selected ResNet50 | EfficientNetB3, ResNet50, and DenseNet121 in a controlled comparison |
| CV | 10-fold runs for selected-model fine-tuning and age ablation | 5 outer × 5 inner grouped CV, repeated with seeds 42/43/44 |
| Metadata | Age ablation; final notebook setting uses age | Image-only (`use_metadata=False`) |
| Input images | Notebook reads fundus image paths through the preprocessing loader | Uses cached, pre-harmonized 300×300 PNGs; runtime harmonization is `none` |
| Fine-tuning | Stages 10/30 in the CV cell; 10-epoch fine-tuning settings in the old notebook | Stages 10/30, 15 epochs per stage at 1e-5 across the three compared architectures |
| Evaluation | One overall final holdout evaluation | Overall plus source-specific holdout diagnostics and patient-bootstrap intervals |
| Saved outputs | Final model and optional age scaler exported to deployment filenames | Per-architecture `.keras` models, nested-CV summaries/tests, holdout diagnostic tables, and plots |

### Source-module changes included in the newer pipeline

The source comparison below is against the source revision associated with the
earlier notebook. Five files changed in `src` in the later pipeline history;
the remaining runtime helpers were not modified in that source diff.

- [`src/preprocessing.py`](../src/preprocessing.py) adds/extends dataset
  validation and fixed target encoding, target-derived feature exclusions,
  source-camera metadata, FOV/illumination harmonization methods, generators
  that accept a harmonization mode, patient-aware splitting helpers, and
  training-only age scaling/class-weight helpers. The experiment-7 notebook
  uses its pre-harmonized cache rather than applying these transforms again
  during each model pass.
- [`src/models.py`](../src/models.py) standardizes the image feature head,
  supports image-only and optional metadata/age branches, and adds robust
  progressive fine-tuning for nested or flattened Keras application backbones
  while keeping BatchNormalization layers frozen.
- [`src/cross_validation.py`](../src/cross_validation.py) grows from a basic
  training/evaluation helper into the experiment controller: fixed
  patient-grouped holdout, nested grouped CV, repeatable multi-seed model
  comparison, inner-only early stopping, staged fine-tuning, final development
  training, one-shot holdout evaluation, paired seed-level tests with
  Holm-adjusted p-values, and fold/config output files.
- [`src/evaluate.py`](../src/evaluate.py) adds robust per-source holdout
  diagnostics: discrimination and calibration metrics, confusion matrices,
  ROC/PR curves, patient-cluster percentile bootstrap intervals, and JSON/CSV
  exports. Its standard prediction and classification metrics remain the
  common interface for fold evaluation too.
- [`src/source_harmonization_papila.py`](../src/source_harmonization_papila.py)
  is new. It is a standalone source-ID/camera probe and PAPILA-only benchmark
  with patient-grouped splits, rather than a required stage of the
  experiment-7 classifier pipeline.

[`src/train.py`](../src/train.py) and
[`src/explainability.py`](../src/explainability.py) provide the shared loss,
training callbacks, and Grad-CAM visualization used by other workflows; they
were not among the source files changed in the comparison above. The
`src/models(temp).py` file is not imported by the experiment-7 notebook.

## Artifacts and reproducibility

The experiment outputs are organized under
[`artifacts/final-model-experiment-7/`](../artifacts/final-model-experiment-7/):

- `nested_cv/nested_cv_config.json`: seeds and full CV/training configuration.
- `nested_cv/nested_cv_fold_metrics.csv`: individual outer-fold results.
- `nested_cv/nested_cv_summary.csv`: model-level means and standard deviations.
- `nested_cv/nested_cv_paired_tests.csv`: paired seed tests and adjusted p-values.
- `models/`: final `.keras` models for the three backbones.
- `holdout_diagnostics/<run>/<model>/`: JSON and CSV metrics, confusion
  matrices, calibration data, and ROC/PR curve data.
- `figures/`: exported nested-CV and holdout comparison plots.

For reproducibility, preserve the dataset/cache version, source exclusions,
seed list, model preprocessing functions, and exact saved model files alongside
the reported metrics. The experiment-7 notebook's training toggle should be
recorded when reproducing a run, since the current saved-output notebook mode
loads prior CV and model artifacts instead of retraining them.
