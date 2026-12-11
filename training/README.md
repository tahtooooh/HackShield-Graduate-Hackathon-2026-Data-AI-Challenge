# VeriClaim model training

Run these commands from the repository root. Use a separate Python environment for
model training so the claims demo can keep its small dependency set.

## Vehicle damage

Install Pillow and NumPy for dataset preparation. The default source is
`data/vehide`, with the original `image/`, `validation/` and two VIA JSON files.
Use `--source "kaggle data"` for this workstation's existing extraction.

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

The transfer model uses a frozen [ImageNet-pretrained ResNet-18 encoder](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
and trains a segmentation decoder on a larger VehiDE split. Install torchvision
from the same PyTorch distribution as torch. The smaller pilot validation set
selects the checkpoint. The comparison excludes those photos from the larger
validation folder, so both models are scored on the same held-out images.

```powershell
python -m training.prepare_vehide --source "kaggle data" --output data/raw/vehide-transfer --train-limit 768 --val-limit 128
python -m training.train_damage_unet --data data/raw/vehide-transfer --validation-data data/raw/vehide-pilot --output runs/damage-resnet18 --encoder resnet18 --epochs 18 --dice-weight 1 --threads 4
python -m training.evaluate_damage --data data/raw/vehide-transfer --exclude-validation data/raw/vehide-pilot --output runs/damage-model-comparison.json runs/damage-unet-dice/best.pt runs/damage-resnet18/best.pt
```

For a second training pass, start from the saved transfer model and update the
last encoder block as well as the segmentation decoder. The first two blocks
stay frozen so their features can be cached. The larger dataset uses the same
original VehiDE train split. Checkpoint and pixel-score cutoff selection use
the earlier 128 comparison photos. The final comparison excludes those photos,
all earlier fusion-evaluation photos, and their exact duplicates.

```powershell
python -m training.prepare_vehide --source "kaggle data" --output data/raw/vehide-refit --train-limit 2048 --val-limit 448
python -m training.train_damage_unet --data data/raw/vehide-refit --validation-data data/raw/vehide-transfer --output runs/damage-resnet18-finetuned --encoder resnet18 --init-checkpoint runs/damage-resnet18/best.pt --fine-tune-encoder --epochs 8 --learning-rate 0.0007 --batch-size 12 --dice-weight 1 --threads 4
python -m training.tune_damage_threshold --validation-data data/raw/vehide-transfer --checkpoint runs/damage-resnet18-finetuned/best.pt --output runs/damage-resnet18-finetuned/calibrated.pt
python -m training.evaluate_damage --data data/raw/vehide-refit --exclude-validation data/raw/vehide-fusion-check --output runs/refit-verification/damage-comparison.json runs/damage-resnet18/best.pt runs/damage-resnet18-finetuned/calibrated.pt
```

### Fine-tuning with a 2 GB GPU

Cache the converted photos once at 160 px. Training reads batches from disk
and applies the same rotation and flip to each photo and mask. The GPU pass
updates the last two encoder stages. Gradient accumulation keeps batches
small enough for a laptop GPU. Use a CUDA build of PyTorch and TorchVision.
FP32 is the default. The FP16 trial on the MX450 produced non-finite loss.
The MX450 run used the CUDA 13.2 wheels in a separate training environment:
`python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132`.
Use `--seed 42 --patience 3` for a seeded run with validation-based early stopping.
The run saves `best.pt`, a resumable `last.pt`, and a per-epoch `curve.csv`.
The loss combines class-weighted cross-entropy with Dice for the foreground
classes. Training applies identical spatial transforms to the image and mask,
with nearest-neighbor sampling for class labels. Color jitter affects the image.

```powershell
python -m training.prepare_vehide --source "kaggle data" --output data/raw/vehide-gpu --val-limit 704
python -m training.prepare_vehide --source "kaggle data" --output data/raw/vehide-fusion-check --train-limit 1 --val-limit 256
python -m training.cache_damage --train-data data/raw/vehide-gpu --validation-data data/raw/vehide-fusion-check --output runs/damage-gpu-cache-160 --size 160
python -m training.finetune_damage_gpu --device cpu --cache runs/damage-gpu-cache-160 --init-checkpoint runs/damage-resnet18-finetuned/calibrated.pt --output runs/damage-scale-warmup --epochs 2 --max-train-photos 4096 --encoder-stages 1 --batch-size 8 --accumulate 2 --threads 6 --learning-rate 0.00036
python -m training.finetune_damage_gpu --device cuda --precision fp32 --cache runs/damage-gpu-cache-160 --init-checkpoint runs/damage-scale-warmup/best.pt --output runs/damage-mx450-fp32 --epochs 1 --encoder-stages 2 --batch-size 12 --accumulate 2 --threads 3 --learning-rate 0.00027
python -m training.tune_damage_threshold --validation-data data/raw/vehide-fusion-check --checkpoint runs/damage-mx450-fp32/best.pt --output runs/damage-mx450-fp32/calibrated.pt --try-flip --class-cutoffs
python -m training.evaluate_damage --data data/raw/vehide-gpu --exclude-validation data/raw/vehide-refit --reference-size 160 --output runs/damage-quality-check/heldout-comparison.json runs/damage-resnet18-finetuned/calibrated.pt runs/damage-mx450-fp32/calibrated.pt
```

The CUDA command uses the full cache. For a shorter trial, set
`--max-train-photos` and lower `--batch-size` if GPU memory runs out.

Select checkpoints, confidence cutoffs and flip averaging on validation. The
held-out comparison excludes earlier validation images by filename and exact
file content. Both checkpoints are scored against the same 160 px masks.

An optional XGBoost experiment refines the U-Net's pixel scores using nearby
predictions and color. It trains on VehiDE training photos outside the set used
to fit the frozen U-Net and serves predictions on CPU. Its validation report records the
actual CUDA device and the score with and without refinement.

```powershell
python -m training.train_damage_refiner --data data/raw/vehide-gpu --exclude-training data/raw/vehide-refit --validation data/raw/vehide-fusion-check --checkpoint runs/damage-resnet18-finetuned/calibrated.pt --output runs/damage-cuda-refiner --photos 1200 --trees 90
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
synthetic intake has an optional benchmark profile for matching tabular inputs.
Its score is available to reviewers alongside the claim-scoring rules.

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

The expanded benchmark trains on 1994 through June 1995, selects a candidate
by average precision and a threshold by F1 from July through December 1995,
then evaluates the selected model on the 1996 records. The XGBoost candidates
can be trained with a [CUDA-enabled XGBoost build](https://xgboost.readthedocs.io/en/stable/gpu/index.html).

```powershell
python -m pip install xgboost
python -m training.refit_fraud --xgboost-device cuda --output runs/fraud-refit
```

## Outputs

Each run writes a checkpoint and `metrics.json` to its output folder. Git
ignores raw datasets, converted images, exploratory checkpoints, local reports,
and training environments. Export the selected checkpoints to a new folder for
the prototype. The exporter verifies the untouched encoder blocks against
TorchVision and packages the fine-tuned tensors and the fraud runtime settings.

```powershell
python -m training.export_demo_models --damage runs/damage-mx450-fp32/calibrated.pt --fraud runs/fraud-refit/fraud.joblib --output runs/demo-export
```

The checked-in [models/](../models/) directory contains the selected export.

## Final evaluation

Freeze the checkpoints before evaluation. The split command checks all 11,621 labelled training photographs against the supplied validation pool by name and SHA-256, replays seed 42, and reserves the first 704 distinct-from-training validation photographs used by earlier runs. The first 256 in that reserved window are the calibration set used for the shipped checkpoint. The final 256 come from the remainder, after duplicate and prior-use checks. The protocol checks exact files. VehiDE has limited incident-level grouping information, so visually similar photographs can still occur across splits.

```powershell
python -m training.create_damage_holdout --source "kaggle data" --output runs/final-audit/vehide-final
python -m training.score_damage_holdout --split runs/final-audit/vehide-final --output runs/final-audit/damage runs/damage-resnet18-finetuned/calibrated.pt models/damage.pt
python -m training.score_fraud_holdout --output runs/final-audit/fraud.json
```

The earlier damage checkpoint is reproduced by the second training pass above. A fresh run of the final-test commands requires new output directories. The final-test metrics are separate from earlier checkpoint selection and release checks.
To evaluate only the shipped checkpoint on a fresh checkout, omit the earlier checkpoint argument.

| Damage checkpoint | Mean IoU | Mean Dice/F1 | Pixel accuracy | CPU mean / p95 |
| --- | ---: | ---: | ---: | ---: |
| Earlier fine-tuned model | 24.21% | 37.58% | 79.05% | 28.21 / 49.10 ms |
| Shipped model | 32.21% | 47.52% | 82.64% | 67.63 / 124.70 ms |

256 images evaluated, 0 skipped. IoU and Dice average the seven damage classes. Pixel accuracy includes background. Both predictions were compared to 160 px ground-truth masks. The CPU timings include the forward pass, flip averaging where enabled and cutoffs. The report includes per-class precision, recall, Dice and IoU, the checkpoint hashes, and local PNG overlays for high-error false-positive and false-negative examples. For the shipped model, tears remain the weakest class at 12.76% IoU.

| Damage class | Precision | Recall | IoU |
| --- | ---: | ---: | ---: |
| Broken light | 44.91% | 48.79% | 30.52% |
| Missing part | 55.50% | 60.47% | 40.72% |
| Dent | 42.74% | 32.70% | 22.74% |
| Tear | 26.42% | 19.79% | 12.76% |
| Puncture | 63.16% | 42.62% | 34.13% |
| Paint scratch | 45.45% | 51.94% | 31.99% |
| Broken glass | 59.09% | 82.73% | 52.60% |

The shipped historical-fraud checkpoint used 8,762 training rows and 2,575 late-1995 calibration rows. Its unchanged threshold of **0.01421** was tested on **4,083** labelled 1996 rows. Precision was **10.62%**, recall **86.85%**, and F1 **18.93%**. The confusion matrix was 2,313 true negatives, 1,557 false positives, 28 false negatives and 185 true positives. Single-profile CPU processing averaged 16.04 ms with a p95 of 29.78 ms. The local JSON includes the score bins and anonymized error examples. This high false-positive rate makes the output suitable only as an advisory risk indicator for this benchmark.

Image overlays, split manifests, reports and raw data are stored locally under ignored paths. The checked-in model files are inference artifacts. Use only trusted local checkpoint sources because the historical scikit-learn pipeline uses joblib serialization.
