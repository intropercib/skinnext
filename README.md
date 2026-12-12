# HAM10000 Skin Lesion Classification

Seven-class classification of dermoscopic images from HAM10000 (akiec, bcc, bkl, df, mel, nv, vasc) with PyTorch and timm. The final model is a 5-fold ConvNeXt-Tiny ensemble at 384x512 input with post-hoc temperature scaling and logit adjustment.

## Objective

Build a classifier whose reported performance can be trusted:

- Images of the same lesion, or near-duplicates, are kept on one side of every split.
- The test set is frozen once and read only by the final evaluation.
- Results are judged by balanced accuracy, melanoma sensitivity and calibration (ECE), with cluster-bootstrap intervals.
- Acceptance is checked against seven pass/fail gates (G1 to G7) set before the experiments.

Research use only. It is not a diagnostic tool.

## Method in brief

- **Splits:** images joined by lesion id or perceptual-hash distance <= 2 form groups. Groups with conflicting labels are removed. One of 7 group folds is the frozen test set; the rest is split into 5 development folds.
- **Training:** AdamW, warm-up plus cosine schedule, EMA weights, label smoothing, CutMix, D4 augmentation, square-root class sampling, mixed precision.
- **Inference:** 5 fold models x 8 D4 views, then `softmax((z - tau * log prior) / T)` with T and tau fitted on out-of-fold predictions only.

## Layout

```
configs/
  base.yaml            every parameter (single source of truth)
  exp.yaml             one block per experiment, overriding base.yaml
src/
  config.py            config loading, paths and run directories
  data/                audit, grouped splits, dataset, sampler, transforms
  models/              model factory, EMA
  train/               training engine, losses
  eval/                metrics, bootstrap, plots
  inference/           TTA prediction
experiments/
  run_cv.py            run(exp=...) cross-validation for one experiment
  tune_optuna.py       hyper-parameter search on one fold
  smoke.py             quick sanity checks before a long run
  common.py            shared experiment helpers
main.py                final training of e9_final on all development folds
posthoc/
  calibration.py       temperature and logit adjustment
  evaluate_test.py     the only script that reads the test set
  gates.py, audits.py  gate checks, periphery and histopathology audits
  sweep_tau.py, operating_point_plot.py, compare_runs.py
  gradcam.py, gradcam_corner_check.py
  export_app_models.py copies the final ensemble and calibration into app/models
app/                   stand-alone Streamlit app, independent of runs/
  app.py               user interface
  predictor.py         inference: D4 TTA, calibration, Grad-CAM
  models/              fold weights and model.json (written by the export step)
  requirements.txt     app-only dependencies
utils/                 logger, seed, device, helpers
docs/                  reports, figures, latex src
data/raw/              !! KEEP YOU DATA original HAM10000 images and metadata !!
```

## Setup

Follow these steps to set up and run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/intropercib/skinnext.git
cd skinnext
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app/app.py
```


## Usage

There is no command line. Each step is a Python call from the project root.

```python
from experiments.run_cv import run
run(exp="e0_smoke")             # sanity checks
run(exp="e1_baseline")          # cross-validation on folds 0 and 1
run(exp="e6_convnext_384")      # any block of configs/exp.yaml

from main import main
main(exp="e9_final")            # final training, all folds

from posthoc.evaluate_test import run as evaluate
evaluate("e9_final", overrides={"eval": {"allow_retest": True}})   # test set, once
```

The app needs the final models exported once, after the test evaluation:

```python
from posthoc.export_app_models import run as export
export("e9_final")              # writes app/models/fold*.pt and model.json
```

```
streamlit run app/app.py
```

`app/` reads only `app/models`, so it can be copied and run on its own. Weights are about 110 MB per fold (`export("e9_final", half=True)` halves that).

To change a setting, edit `configs/base.yaml` or add an override block in `configs/exp.yaml`. A key missing from `base.yaml` cannot be overridden, so a typo raises an error.

## Outputs

Each run writes checkpoints, logs, out-of-fold and test logits, metrics with intervals and the gate table under `runs/<exp>/` and `logs/`. Post-hoc scripts read those logits, so calibration and gate checks can be rerun without retraining. The app does not use these folders.

## Citation of data

Tschandl, Rosendahl and Kittler, "The HAM10000 dataset", Scientific Data 5, 180161 (2018).
