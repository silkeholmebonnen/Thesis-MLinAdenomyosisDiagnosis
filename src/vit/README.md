# Vision transformer pipeline

A pretrained 2D vision transformer extracts a feature vector from every slice of a volume. The slice features are then classified with one of two strategies:

- **Simple classifiers** ([simple_classifiers/](simple_classifiers/)): logistic regression or random forest, at
  - **volume level** (`mean` / `max`): the slice features are pooled into one feature vector per volume, and the volume is classified, or
  - **slice level** (`independent`): each slice is classified separately, and the slice probabilities are averaged per volume.
- **Attention MIL** ([attention_mil/](attention_mil/)): a small network learns an attention weight for each slice, pools the slice features with these weights, and classifies the pooled vector.

Step 1 (feature extraction) is shared. After it, follow either [2a–3a](#simple-classifiers) or [2b–3b](#attention-mil).

All commands are run from the **root of the repository**. See the [root README](../../README.md) for the demo data and the setup.

## 1. Extract features

[feature_extraction/extract_features_all.py](feature_extraction/extract_features_all.py) runs a pretrained vision transformer on every 2D slice of each volume and saves the slice features to `data/features/{model}_view{axis}_features_all.npz`.

```bash
python3 src/vit/feature_extraction/extract_features_all.py --model dinov3 --axis 1
python3 src/vit/feature_extraction/extract_features_all.py --model dinov3 --axis 2
```

- `--model`: `dinov3`, `usf-mae` or `swin`
- `--axis`: the axis the volume is sliced along (the "view")

Extract both axis 1 and axis 2. Both classification strategies use view 1 or view 2 depending on the MUSA feature:

| View 1 | View 2 |
|---|---|
| `asymmetrical`, `fan shaped`, `globular`, `myometrial cysts` | `echogenic`, `interupted jz`, `irregular jz` |

The `dinov3` and `swin` weights are downloaded automatically from HuggingFace the first time they are used. The `usf-mae` weights are not included in the repository. To use `usf-mae`, download `USF-MAE_full_pretrain_43dataset_100epochs.pt` from the [USF-MAE checkpoints](https://github.com/Yusufii9/USF-MAE#-checkpoints) and place it in a `pretrained_weights/` folder in the repository root.

UltraSam, which was also used in the thesis, is not included. See [feature_extraction/README.md](feature_extraction/README.md) for why.

## Simple classifiers

### 2a. Train

[simple_classifiers/classifier_n_slices.py](simple_classifiers/classifier_n_slices.py) trains a classifier for one MUSA feature with 5-fold cross-validation (grouped by record_id) on the development volumes. It saves the 5 fold models and the cross-validation metrics in `results/`.

```bash
python3 -m src.vit.simple_classifiers.classifier_n_slices \
    --feature_ex_model dinov3 \
    --musa_feature globular \
    --feature_type independent \
    --classification_model logistic_regression
```

- `--feature_ex_model`: the model used in step 1 (`dinov3`, `usf-mae`, `swin`)
- `--musa_feature`: `asymmetrical`, `echogenic`, `fan shaped`, `globular`, `interupted jz`, `irregular jz` or `myometrial cysts`. Wrap names with spaces in quotes, e.g. `"fan shaped"`.
- `--feature_type`: `independent` (slice level), `mean` or `max` (volume level)
- `--classification_model`: `logistic_regression` or `random_forest`

The view, the number of slices and the logistic regression `C` for each MUSA feature are the values chosen in the thesis. They are set in `main()` of the script.

The cross-validation metrics are written to `results/{classification_model}/{feature_ex_model}/{musa_feature}/{feature_type}/view_{view}/hospital_all/{n}_middle_slices_with_hyper_tuning/validation/metrics.csv`.

### 3a. Test

[simple_classifiers/test_classifier.py](simple_classifiers/test_classifier.py) loads the 5 fold models from step 2a and evaluates each of them on the test volumes. Use the same arguments as in step 2a:

```bash
python3 -m src.vit.simple_classifiers.test_classifier \
    --feature_ex_model dinov3 \
    --musa_feature globular \
    --feature_type independent \
    --classification_model logistic_regression
```

The mean and standard deviation of the test AUC over the 5 fold models are written to `results_test_cleaned/{classification_model}/{feature_ex_model}/{musa_feature}/{feature_type}/view_{view}/{n}_middle_slices/metrics.csv`. The predicted probabilities for each fold model are in the `{fold}/posterier/` subfolders.

## Attention MIL

### 2b. Train

[attention_mil/cross_validation.py](attention_mil/cross_validation.py) trains the attention MIL model for one MUSA feature with 5-fold cross-validation (grouped by record_id) on the development volumes. Training stops early when the validation loss stops improving, and the best checkpoint of each fold is kept.

```bash
python3 -m src.vit.attention_mil.cross_validation \
    --feature_ex_model dinov3 \
    --musa_feature globular \
    --hidden_dim 16
```

- `--feature_ex_model`: the model used in step 1 (`dinov3`, `usf-mae`, `swin`)
- `--musa_feature`: the MUSA feature to predict (same names as in step 2a)
- `--hidden_dim`: size of the hidden layer in the attention network. The thesis used 16, which is also what the test script expects by default. The script's own default is 128.
- Optional: `--epochs` (default 100), `--patience` (early-stopping patience, default 15), `--lr` (default 1e-4), `--batch_size` (default 16), `--no-weighted` (turns off the class-imbalance weight in the loss)

The view and the number of slices are set from the MUSA feature, as in step 2a. The `--view` and `--n_slices` arguments are not used.

The results are written to `results/attention_mil/{feature_ex_model}/{musa_feature}/{view}/{n}_middle/hidden_dim_{hidden_dim}/`:

- `cv_summary.csv`: mean and standard deviation of the validation AUC over the folds
- `fold_results.csv` and `cv_predictions.csv`: the AUC and the predicted probabilities per fold
- `fold_{k}/`: the best checkpoint (`best.ckpt`), the loss curve, and a plot of the attention weights for the first validation volume

### 3b. Test

[attention_mil/test_set.py](attention_mil/test_set.py) loads the 5 fold checkpoints from step 2b and evaluates each of them on the test volumes:

```bash
python3 -m src.vit.attention_mil.test_set \
    --feature_ex_model dinov3 \
    --musa_feature globular \
    --hidden_dim 16
```

`--hidden_dim` must match the value used in step 2b.

The mean and standard deviation of the test AUC over the 5 fold models are written to `results_test_cleaned/attention_mil/{feature_ex_model}/{musa_feature}/{view}/{n}_middle/cv_summary.csv`, with the predicted probabilities in `cv_predictions.csv`.
