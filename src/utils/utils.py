import os
from pathlib import Path

import numpy as np
import pandas as pd

# Repo root, so paths work regardless of the working directory
REPO_ROOT = Path(__file__).resolve().parents[2]

MAPPING_FILE = REPO_ROOT / "data/annotations/random_annotations.csv"
LABEL_COL = [
    "myometrial cysts",
    "hyperechogenic",
    "echogenic",
    "globular",
    "asymmetrical",
    "fan shaped",
    "irregular jz",
    "interupted jz",
]
NII_PATH = REPO_ROOT / "data/volumes"
FEATURE_DIR = REPO_ROOT / "data/features"
# In the thesis, TEST_PATH had duplicate scans removed and TEST_PATH_DUP did not.
# The demo data has no duplicates, so both point to the same file.
TEST_PATH = REPO_ROOT / "data/annotations/test_image_ids.csv"
TEST_PATH_DUP = REPO_ROOT / "data/annotations/test_image_ids.csv"


def get_feature_path(feature_ex_model, view):
    """Path of the .npz written by src/vit/feature_extraction/extract_features_all.py."""
    return FEATURE_DIR / f"{feature_ex_model}_view{view}_features_all.npz"


def get_device():
    """CUDA (cluster) > MPS (Apple Silicon) > CPU."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Version 1
def get_data(data_type, feature_filepath, subset="dev"):
    data = np.load(feature_filepath)

    test_reserved_img_ids = np.genfromtxt(TEST_PATH_DUP, skip_header=1)

    mapping = pd.read_csv(MAPPING_FILE)
    mapping = mapping.dropna(subset=LABEL_COL)

    correct_label_mask = np.isin(data["image_ids"], mapping["image_id"])
    image_ids = data["image_ids"][correct_label_mask]
    features = data[data_type][correct_label_mask]
    patient_ids = data["patient_ids"][correct_label_mask]

    # print(f"length of image_ids before removing: {len(image_ids)}")

    test_reserved_img_ids = test_reserved_img_ids.astype(image_ids.dtype)

    # Boolean mask: True = keep, False = drop, reserved for test
    is_test = np.isin(image_ids, test_reserved_img_ids)
    if subset == "dev":
        keep_mask = ~is_test
    elif subset == "test":
        keep_mask = is_test

    if subset != "all":
        image_ids = image_ids[keep_mask]
        features = features[keep_mask]
        # test_reserved_patient_ids = patient_ids[~keep_mask]
        patient_ids = patient_ids[keep_mask]

        # print(f"length of image_ids after removing (should be 122 less than before): {len(image_ids)}")

        n_matched = is_test.sum()
        if n_matched != len(test_reserved_img_ids):
            print(
                f"WARNING: expected to remove {len(test_reserved_img_ids)} ids, "
                f"but only matched {n_matched} in image_ids. Check dtypes/values."
            )

        # print(f"Train and test image ids is disjoint: "
        #       f"{set(image_ids.tolist()).isdisjoint(set(test_reserved_img_ids.tolist()))}")

        # print(f"Train and test patient ids is disjoint: "
        #     f"{set(patient_ids.tolist()).isdisjoint(set(test_reserved_patient_ids.tolist()))}")

    labels = mapping[mapping["image_id"].isin(image_ids)][LABEL_COL]

    # print(f"shape of features: {features.shape}")
    # print(f"shape of labels: {labels.shape}")
    # print(f"shape of patient: {patient_ids.shape}")

    return features, labels, patient_ids, image_ids


# Used for plotting
def get_data_all_slices(feature_filepath, development=True):
    data = np.load(feature_filepath)

    all_image_ids = data["image_ids"]
    all_patient_ids = data["patient_ids"]
    all_lengths = data["lengths"]
    flat = data["stacked_flat"]
    offsets = data["offsets"]

    test_reserved_img_ids = np.genfromtxt(TEST_PATH_DUP, skip_header=1)

    mapping = pd.read_csv(MAPPING_FILE).dropna(subset=LABEL_COL)

    has_label = np.isin(all_image_ids, mapping["image_id"])
    test_reserved_img_ids = test_reserved_img_ids.astype(all_image_ids.dtype)
    is_test = np.isin(all_image_ids, test_reserved_img_ids)

    split_mask = ~is_test if development else is_test
    keep_mask = has_label & split_mask
    keep_idx = np.flatnonzero(keep_mask)

    image_ids = all_image_ids[keep_idx]
    patient_ids = all_patient_ids[keep_idx]
    lengths = all_lengths[keep_idx]
    features = [flat[offsets[i] : offsets[i + 1]] for i in keep_idx]  # [D_i, 768] each
    labels = mapping.set_index("image_id")[LABEL_COL].loc[image_ids].to_numpy()

    features_by_image = dict(zip(image_ids, features))

    assert len(labels) == len(features)
    assert len(image_ids) == len(patient_ids) == len(lengths) == len(features)
    assert all(f.shape[0] == l for f, l in zip(features, lengths))

    n_matched = is_test.sum()
    if n_matched != len(test_reserved_img_ids):
        print(
            f"expected to remove {len(test_reserved_img_ids)} ids, "
            f"but only matched {n_matched} in image_ids"
        )

    # print(f"shape of features: {len(features_by_image.keys())}")
    # print(f"shape of labels: {labels.shape}")
    # print(f"shape of patient: {patient_ids.shape}")

    return features_by_image, labels, patient_ids, image_ids, lengths


# Version 2
def get_data_n_slices(
    feature_filepath, n, development=True, which="middle", incl_dup=True
):
    data = np.load(feature_filepath)

    all_image_ids = data["image_ids"]
    all_patient_ids = data["patient_ids"]
    # all_lengths = data["lengths"]
    flat = data["stacked_flat"]
    offsets = data["offsets"]

    if incl_dup:
        test_reserved_img_ids = np.genfromtxt(TEST_PATH_DUP, skip_header=1)
    else:
        test_reserved_img_ids = np.genfromtxt(TEST_PATH, skip_header=1)

    mapping = pd.read_csv(MAPPING_FILE).dropna(subset=LABEL_COL)

    has_label = np.isin(all_image_ids, mapping["image_id"])
    test_reserved_img_ids = test_reserved_img_ids.astype(all_image_ids.dtype)
    is_test = np.isin(all_image_ids, test_reserved_img_ids)

    split_mask = ~is_test if development else is_test
    keep_mask = has_label & split_mask
    keep_idx = np.flatnonzero(keep_mask)

    image_ids = all_image_ids[keep_idx]
    patient_ids = all_patient_ids[keep_idx]
    if which == "middle":
        features = np.array(
            [middle_n_slices(flat[offsets[i] : offsets[i + 1]], n) for i in keep_idx]
        )  # [n, 768] each
    elif which == "spread_80p":
        features = np.array(
            [
                spread_n_slices_middle(flat[offsets[i] : offsets[i + 1]], n)
                for i in keep_idx
            ]
        )  # [n, 768] each
    else:
        features = np.array(
            [spread_n_slices(flat[offsets[i] : offsets[i + 1]], n) for i in keep_idx]
        )  # [n, 768] each
    labels = mapping.set_index("image_id")[LABEL_COL].loc[image_ids]

    return features, labels, patient_ids, image_ids


def middle_n_slices(features, n):
    """features: [D, 768] -> [n, 768]. Crop the middle n if D >= n, else resample up to n."""
    D = features.shape[0]
    if D >= n:
        start = (D - n) // 2
        return features[start : start + n]
    if D == 1:
        return np.repeat(features, n, axis=0)

    pos = np.linspace(0, D - 1, n)  # n positions across the D existing slices

    idx = np.rint(pos).astype(int)
    return features[idx]


def spread_n_slices(features, n):
    """features: [D, 768] -> [n, 768], sampled evenly across the whole volume."""
    D = features.shape[0]
    if D == 1:
        return np.repeat(features, n, axis=0)
    if n == 1:
        return features[D // 2][None]  # single sample: take the middle slice

    pos = np.linspace(0, D - 1, n)  # n positions spanning the whole volume

    idx = np.rint(pos).astype(int)
    return features[idx]


def spread_n_slices_middle(features, n):
    """features: [D, 768] -> [n, 768], sampled evenly across the middle `frac` of the volume."""
    D = features.shape[0]
    frac = 0.8
    if D == 1:
        return np.repeat(features, n, axis=0)
    if n == 1:
        return features[D // 2][None]

    margin = (1 - frac) / 2
    start = margin * (D - 1)
    end = (1 - margin) * (D - 1)
    pos = np.linspace(start, end, n)  # n positions over the middle frac

    idx = np.rint(pos).astype(int)
    return features[idx]


def find_nii_path(image_id, nii_base_path):
    """Find NIfTI file containing zero-padded image_id in its filename."""
    # Zero-pad to 6 digits (matching filename pattern). Also matches the
    # 8-digit padded filenames used on the cluster, which contain the 6-digit form.
    img_id_str = str(image_id).zfill(6)
    # List all .nii files in the directory
    for fname in os.listdir(nii_base_path):
        if fname.endswith(".nii.gz") and img_id_str in fname:
            return os.path.join(nii_base_path, fname)
    return None


def get_data_paths(development=True, dedup=True):

    if dedup == True:
        test_reserved_img_ids = np.genfromtxt(TEST_PATH, skip_header=1)
    else:
        test_reserved_img_ids = np.genfromtxt(TEST_PATH_DUP, skip_header=1)

    mapping = pd.read_csv(MAPPING_FILE).dropna(subset=LABEL_COL)

    # Find paths for all image_ids (returns None if not found)
    selected_files = [
        find_nii_path(img_id, NII_PATH) for img_id in mapping["image_id"].values
    ]

    # Filter to only existing files (non-None paths)
    valid_selected = [f for f in selected_files if f is not None]
    # print(f"Valid NIfTI files: {len(valid_selected)}")

    # Get valid indices to extract labels/patient_ids
    valid_indices = [i for i, f in enumerate(selected_files) if f is not None]
    patient_ids = mapping.iloc[valid_indices]["record_id"].values
    image_ids = mapping.iloc[valid_indices]["image_id"].values

    test_reserved_img_ids = test_reserved_img_ids.astype(image_ids.dtype)
    is_test = np.isin(image_ids, test_reserved_img_ids)

    if development:
        keep_mask = ~is_test
    else:
        keep_mask = is_test

    image_ids = image_ids[keep_mask]
    # test_reserved_patient_ids = patient_ids[~keep_mask]
    patient_ids = patient_ids[keep_mask]

    labels = mapping.iloc[valid_indices][keep_mask][LABEL_COL]
    valid_selected = np.array(valid_selected)
    valid_selected = valid_selected[keep_mask]

    # print(f"Train and test image ids is disjoint: "
    #       f"{set(image_ids.tolist()).isdisjoint(set(test_reserved_img_ids.tolist()))}")

    # print(f"Train and test patient ids is disjoint: "
    #     f"{set(patient_ids.tolist()).isdisjoint(set(test_reserved_patient_ids.tolist()))}")
    # print(f"shape of selected: {valid_selected.shape}")
    # print(f"shape of images_ids: {image_ids.shape}")
    # print(f"shape of patient: {patient_ids.shape}")
    # print(f"shape of labels: {labels.shape}")

    return image_ids, patient_ids, labels, valid_selected
