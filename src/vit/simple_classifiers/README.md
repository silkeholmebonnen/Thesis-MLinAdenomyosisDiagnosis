# Simple classifiers

Logistic regression and random forest classifiers trained on the slice features from the vision transformer. Run the feature extraction first (step 1 in the [vision transformer README](../README.md)).

All commands are run from the **root of the repository**.

| File | Purpose |
|---|---|
| [classifier_n_slices.py](classifier_n_slices.py) | Trains the models |
| [test_classifier.py](test_classifier.py) | Evaluates the trained models on the test set |
| [classifier_optuna_hyper_param.py](classifier_optuna_hyper_param.py) | Finds the best hyperparameters for random forest and logistic regression |
| [classifier_n_slices_varing_training_size.py](classifier_n_slices_varing_training_size.py) | The varying training dataset size experiment |

The scripts share these arguments:

- `--feature_ex_model`: the feature extraction model (`dinov3`, `usf-mae`, `swin`)
- `--musa_feature`: `asymmetrical`, `echogenic`, `fan shaped`, `globular`, `interupted jz`, `irregular jz` or `myometrial cysts`. Wrap names with spaces in quotes, e.g. `"fan shaped"`.
- `--feature_type`: `independent` (each slice is classified, and the slice probabilities are averaged per volume), `mean` or `max` (the slice features are pooled into one feature vector per volume)
- `--classification_model`: `logistic_regression` or `random_forest`
