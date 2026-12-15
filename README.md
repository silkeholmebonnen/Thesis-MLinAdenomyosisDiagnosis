# Thesis - ML in Adenomyosis Diagnosis

This is a thesis taking place at the IT University of Copenhagen in the fall of 2026. The thesis investigates classification of the Morphological Uterus Sonographic Assessment (MUSA) features associated with adenomyosis in 3D ultrasound volumes of the uterus. The thesis compares two kinds of models: 3D ResNets pretrained on medical volumes (MedicalNet) and 2D vision transformers (DINOv3, USF-MAE, Swin, UltraSam). The 2D vision transformers are used as frozen feature extractors. Both Multiple Instance Learning (MIL) and simple classification approaches are explored.
The code is in `src/`, where the 3D ResNet code is located in `src/resnet/` and the 2D vision transformer code is located in `src/vit/`, with the simple classification code in `src/vit/simple_classifiers/`, and the MIL code in `src/vit/attention_mil/`.

The experiments were originally run on the Gefion supercomputer, but the code in `src/vit/`, `src/resnet/` and `src/utils/utils.py` has been modified to run on a laptop with an Apple M3 chip. The rest of the code has not been modified (see [Code that has not been adapted](#code-that-has-not-been-adapted)).

The data used in the thesis is not publicly available. Instead, 12 ultrasound volumes from the public [UterUS](https://github.com/UL-FRI-LGM/UterUS/tree/main) dataset ([volumes_without_annotations](https://github.com/UL-FRI-LGM/UterUS/tree/main/dataset/volumes_without_annotations)) are used to demonstrate the code and methods from the thesis. This data is in `data/volumes`. Random annotations were made for these volumes and these are located in `data/annotations`.

## Demo data

| UterUS file | File in `data/volumes` | `image_id` | Used for |
|---|---|---|---|
| `07_01.nii.gz` … `07_10.nii.gz` | `07_000701.nii.gz` … `07_000710.nii.gz` | 701 … 710 | Development (training / cross-validation) |
| `04_37.nii.gz`, `04_38.nii.gz` | `04_000437.nii.gz`, `04_000438.nii.gz` | 437, 438 | Test set |

The files are renamed so that they contain the zero-padded 6-digit `image_id`, which is the filename format the thesis code uses to find a volume.

The annotations are in `data/annotations`:

- `random_annotations.csv` has one row per volume with `image_id`, `record_id` (patient id) and the 8 MUSA features. The labels are random. They are not real annotations. Each label is split 5/5 across the 10 development volumes so that every cross-validation fold contains both classes. The two test volumes have opposite labels so that the test AUC can always be computed.
- `test_image_ids.csv` lists the `image_id`s held out as the test set (437 and 438).

Each volume is given its own `record_id`, because cross-validation is split by `record_id` and requires at least 5 different values.

Because the labels are random and there are very few volumes, the AUC values the demo produces mean nothing. The demo only shows that the pipeline runs end to end.

## Setup

Install the dependencies (Python 3.11 was used):

```bash
pip install torch timm nibabel numpy pandas pillow tqdm scikit-learn optuna matplotlib joblib pytorch-lightning monai huggingface_hub
```

The code automatically uses a CUDA GPU, an Apple Silicon GPU or the CPU, in that order. The `dinov3` and `swin` weights are downloaded automatically. The `usf-mae` and 3D ResNet (MedicalNet) weights must be downloaded manually into a `pretrained_weights/` folder in the repository root, as described in the [vision transformer README](src/vit/README.md) and the [3D ResNet README](src/resnet/README.md). The UltraSam weights are not included in this repository because its OpenMMLab dependencies do not install on my local setup. See [src/vit/feature_extraction/README.md](src/vit/feature_extraction/README.md) for details.

All commands are run from the root of the repository.

## Pipelines

The thesis compares two kinds of models. Each has its own README with a step-by-step guide to running it on the demo data:

- **Vision transformer pipeline**, [src/vit/README.md](src/vit/README.md): a pretrained 2D vision transformer (DINOv3, USF-MAE or Swin) extracts features from each slice of the volume. The slice features are then classified either with simple classifiers (logistic regression or random forest, at volume or slice level) or with attention MIL.
- **3D ResNet pipeline**, [src/resnet/README.md](src/resnet/README.md): a 3D ResNet, pretrained on medical volumes (MedicalNet), is fine-tuned on the whole volume.

## Code that has not been adapted

The following code is included as it was used on Gefion. It has not been modified to work with the demo data, so it will give errors if you try to run it:

- `src/meta/`: analysis of the metadata and the dataset (e.g. prevalence, duplicates and patient counts).
- `src/plot/`: scripts that make the plots used in the thesis from the results.
- `src/utils/train_test_split.py`: the script that created the test split (`test_image_ids.csv`) from the original data.

This code still refers to file paths on Gefion and to the original data and results, which are not part of this repository. Some of it also needs packages that are not in the install command above. It is included so that the thesis analysis can be read, not so that it can be run.

## Notes

Weekly meeting notes can be found in [WeeklyMeetings.md](WeeklyMeetings.md).
