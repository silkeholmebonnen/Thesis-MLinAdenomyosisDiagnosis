# 3D ResNet pipeline

A 3D ResNet is fine-tuned on the whole ultrasound volume. Unlike the [vision transformer pipeline](../vit/README.md), there is no separate feature-extraction step: the network is trained end to end on the volumes.

- **Backbone:** a 3D ResNet-18 or ResNet-50 from MONAI, initialised with [MedicalNet](https://huggingface.co/TencentMedicalNet) weights (pretrained on 23 medical 3D segmentation datasets). See [Pretrained weights](#pretrained-weights) below.
- **Head:** global average pooling followed by a linear layer with one output (one MUSA feature per model).
- **Preprocessing:** each volume is cropped to its non-zero region, percentile-normalised to [0, 1] and resized to 192 × 192 × 192 voxels.

All commands are run from the **root of the repository**. See the [root README](../../README.md) for the demo data and the setup.

## Pretrained weights

The MedicalNet weights are not included in the repository and must be downloaded manually before training:

1. Download `resnet_18_23dataset.pth` from [TencentMedicalNet/MedicalNet-Resnet18](https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet18) (or `resnet_50_23dataset.pth` from [TencentMedicalNet/MedicalNet-Resnet50](https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet50) to use `--pretrained_model resnet_50`).
2. Place the file in a `pretrained_weights/` folder in the repository root, keeping the filename:

```
pretrained_weights/
└── resnet_18_23dataset.pth
```

The code only loads the weights from this folder. If the file is missing, training stops with an error.

## 1. Train

[cross_validate.py](cross_validate.py) trains the model for one MUSA feature with 5-fold cross-validation (grouped by record_id) on the development volumes. Training stops early when the validation loss stops improving, and the best checkpoint of each fold is kept.

```bash
python3 -m src.resnet.cross_validate \
    --musa_feature globular \
    --pretrained_model resnet_18 \
    --batch_size 1 \
    --epochs 1
```

- `--musa_feature`: `asymmetrical`, `echogenic`, `fan shaped`, `globular`, `interupted jz`, `irregular jz` or `myometrial cysts`. Wrap names with spaces in quotes, e.g. `"fan shaped"`.
- `--pretrained_model`: `resnet_18` (default) or `resnet_50`
- `--batch_size`: default 8, which was used on the cluster GPU
- `--epochs`: default 100, with early stopping
- Optional: `--patience` (early-stopping patience, default 15), `--lr` (default `1e-4`), `--weight_decay` (default 0.01)

**Running on a laptop:** the volumes are large, so training is slow and uses a lot of memory. Use `--batch_size 1`; the default of 8 does not fit. One epoch takes about 1 minute per fold, so the command above (1 epoch) takes about 5-6 minutes for the 5 folds. That is enough to check that the pipeline runs.

The results are written to `results/resnet_3d/{musa_feature}/{pretrained_model}/size_192/lr_{lr}/`, where the learning rate is written out in full, e.g. `lr_0.0001`:

- `cv_summary.csv`: mean and standard deviation of the validation AUC over the folds
- `fold_results.csv` and `cv_predictions.csv`: the AUC and the predicted probabilities per fold
- `fold_{k}/`: the best checkpoint (`best.ckpt`), the loss curve and the training logs

## 2. Test

[test_set.py](test_set.py) loads the 5 fold checkpoints from step 1 and evaluates each of them on the test volumes:

```bash
python3 -m src.resnet.test_set \
    --musa_feature globular \
    --resnet_model resnet_18 \
    --batch_size 1
```

- `--resnet_model`: the `--pretrained_model` used in step 1 (default `resnet_18`)
- `--lr`: the learning rate used in step 1, if it was not the default `1e-4`. It selects which trained models are loaded.

The mean and standard deviation of the test AUC over the 5 fold models are written to `results_test_cleaned/resnet/{musa_feature}/cv_summary.csv`, with the predicted probabilities in `cv_predictions.csv`. The output folder does not include the model name, so testing `resnet_50` overwrites the `resnet_18` results for the same MUSA feature.
