# Attention MIL

An attention-based multiple instance learning (MIL) model trained on the slice features from the vision transformer. A small network gives each slice an attention weight, the slice features are pooled with these weights, and a linear layer classifies the pooled vector. Run the feature extraction first (step 1 in the [vision transformer README](../README.md)).

All commands are run from the **root of the repository**.

| File | Purpose |
|---|---|
| [cross_validation.py](cross_validation.py) | Trains the models with 5-fold cross-validation |
| [test_set.py](test_set.py) | Evaluates the trained models on the test set |
| [binary_attention_mil.py](binary_attention_mil.py) | The attention MIL model |
| [train.py](train.py) | The training loop for one fold (early stopping, checkpointing, loss curve), used by `cross_validation.py` |

The scripts share these arguments:

- `--feature_ex_model`: the feature extraction model (`dinov3`, `usf-mae`, `swin`)
- `--musa_feature` (called `--musa` in `test_set.py`): `asymmetrical`, `echogenic`, `fan shaped`, `globular`, `interupted jz`, `irregular jz` or `myometrial cysts`. Wrap names with spaces in quotes, e.g. `"fan shaped"`.
- `--hidden_dim`: size of the hidden layer in the attention network. The thesis used 16. It must be the same in both scripts, because `test_set.py` uses it to find the trained models.
