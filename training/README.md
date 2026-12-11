# VeriClaim model training

Run these commands from the repository root. Use a separate Python environment for
model training so the claims demo can keep its small dependency set.

## Vehicle damage

Install Pillow and NumPy for dataset preparation. The local archive extracted to
`kaggle data/`. Use `--source data/vehide` if you extracted it there.

```powershell
python -m pip install pillow numpy
python -m training.prepare_vehide --source "kaggle data" --output data/raw/vehide-pilot --train-limit 192 --val-limit 64
```

The converter keeps the supplied train and validation splits, excludes exact
file duplicates from validation, and writes normalized polygons. Omit the
limits for a full run. Keep the original images and generated data local.

The CPU baselines predict one class per pixel. The mask uses the last annotation
in overlapping regions. Damage mean intersection-over-union (IoU) measures the
average overlap for the seven damage classes, excluding background.

```powershell
python -m pip install scipy scikit-learn joblib
python -m training.train_damage_baseline --data data/raw/vehide-pilot --output runs/damage-random-forest
python -m pip install torch
python -m training.train_damage_unet --data data/raw/vehide-pilot --output runs/damage-unet
python -m training.train_damage_unet --data data/raw/vehide-pilot --output runs/damage-unet-dice --epochs 16 --dice-weight 1
```

YOLO predicts individual damage instances. Use the same split to compare YOLO
runs. Its mask mAP and the semantic models' pixel IoU measure different tasks.

```powershell
python -m pip install ultralytics
python -m training.train_damage --data data/raw/vehide-pilot/dataset.yaml --output runs/damage-yolo
```

The YOLO command starts from the official `yolo26n-seg.pt` weights. Start with CPU
on a small dataset or set `--device 0` in a CUDA-enabled PyTorch environment.
See the [Ultralytics segmentation guide](https://docs.ultralytics.com/tasks/segment/).
Use new output folders for subsequent runs.

## Fraud benchmark

Download `fraud_oracle.csv` from the [organizer-listed Kaggle dataset](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection)
and place it in `data/raw/`. The dataset has historical fraud labels. VeriClaim's
synthetic intake lacks the matching tabular features, so the scoring rules remain
the live demo path.

```powershell
python -m pip install pandas scikit-learn joblib
python -m training.train_fraud --model logistic --output runs/fraud-logistic
python -m training.train_fraud --model boosting --output runs/fraud-boosting
python -m pip install catboost
python -m training.train_fraud --model catboost --output runs/fraud-catboost
```

Fit on 1994, choose the review threshold on 1995, and report results on 1996.
The benchmark uses a fixed list of features and omits identifiers and demographics.
Reported precision and recall describe the dataset labels.

## Outputs

Each run writes a checkpoint and `metrics.json` to its output folder. The raw
datasets, converted images, model checkpoints, local reports, and training
environments are ignored by Git.
