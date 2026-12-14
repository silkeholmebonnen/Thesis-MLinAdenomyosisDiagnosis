#!/usr/bin/env python3
"""
Feature Extraction for Single Model
Extracts 2D slice features from a single pretrained model and saves to disk.

"""

import argparse
import os
from pathlib import Path


import time
import numpy as np
import pandas as pd
import torch
import nibabel as nib
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
import torch.nn.functional as F
import tqdm

# Device: CUDA (cluster) > MPS (Apple Silicon) > CPU
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# Repo root, so paths work regardless of the working directory
REPO_ROOT = Path(__file__).resolve().parents[2]

# Configuration
MAPPING_FILE = REPO_ROOT / "data/annotations/random_annotations.csv"
NII_PATH = REPO_ROOT / "data/volumes"
N_SLICES = 64  # Fixed depth for stacked
BATCH_SIZE = 64  # 4096 on the cluster GPU; keep small for laptop memory

# Feature output directory
FEATURE_DIR = REPO_ROOT / "data/features"

# Local pretrained weights (only needed for usf-mae)
WEIGHTS_DIR = REPO_ROOT / "pretrained_weights"

# Label column
LABEL_COL = (
    "myometrial cysts"  # this is only used to filter for images where we labels for
)

###EDIT HERE ##########################################################
# define your models: 'model_type': (model_name, model_provider, weights_path, feat_dim)
# All available models
FE_MODELS = {
    "dinov3": ("vit_base_patch16_dinov3.lvd1689m", "timm", None, 768),
    "usf-mae": (
        "vit_base_patch16_224.mae",
        "timm",
        WEIGHTS_DIR / "USF-MAE_full_pretrain_43dataset_100epochs.pt",
        768,
    ),
    # UltraSam was used in the thesis but is not included here. Its checkpoint
    # is an OpenMMLab (mmpretrain/mmdet) model: running it needs mmpretrain,
    # mmdet, mmcv and mmengine, which pin old torch versions and need mmcv
    # compiled from source, so they do not install on a recent macOS/torch
    # setup. Porting the weights to timm's SAM ViT is possible but needs extra
    # key remapping and SAM-specific preprocessing (1024px, padding).
    "swin": ("swin_tiny_patch4_window7_224.ms_in22k", "timm", None, 768),
}

def load_and_preprocess(filepath):
    """Load NIfTI and preprocess: crop + percentile normalize."""
    vol = nib.load(filepath).get_fdata().astype(np.float32)

    # Crop foreground (non-zero bounding box + 5 voxel margin)
    nonzero = np.argwhere(vol > 0)
    if len(nonzero) == 0:
        return vol
    mins = np.maximum(nonzero.min(axis=0) - 5, 0)
    maxs = np.minimum(nonzero.max(axis=0) + 5, vol.shape)
    vol = vol[mins[0] : maxs[0], mins[1] : maxs[1], mins[2] : maxs[2]]

    # Percentile normalize to [0, 1]
    p1, p99 = np.percentile(vol[vol > 0], [1, 99])
    vol = np.clip((vol - p1) / (p99 - p1 + 1e-8), 0, 1)

    return vol


####### EDIT HERE ###################################################
def create_model(model_type, model_name, weights_path, feat_dim):
    """Create model based on type."""
    if model_type == "dinov3":
        model = (
            timm.create_model(model_name, pretrained=True, num_classes=0).eval().to(DEVICE)
        )
        transform = create_transform(
            **resolve_data_config(model.pretrained_cfg), is_training=False
        )
    elif model_type == "usf-mae":
        model = timm.create_model(
            model_name, pretrained=False, num_classes=0, global_pool="token"
        )
        weights = torch.load(weights_path, map_location="cpu")
        filtered_weights = {
            key: value
            for key, value in weights.items()
            if not key.startswith("decoder") and key != "mask_token"
        }
        model.load_state_dict(filtered_weights)
        model = model.eval().to(DEVICE)
        transform = create_transform(
            **resolve_data_config(model.pretrained_cfg), is_training=False
        )
    elif model_type == "swin":
        model = (
            timm.create_model(model_name, pretrained=True, num_classes=0).eval().to(DEVICE)
        )
        transform = create_transform(
            **resolve_data_config(model.pretrained_cfg), is_training=False
        )
    # define model and transform for each modeltype. transform is just a callable which takes one image as output and returns the preprocessed torch.tensor
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    return model, transform


def extract_slice_features(
    vol,
    model,
    transform,
    batch_size=256,
    model_provider="timm",
    axis=1,
):
    """Extract features for all slices along axis specified."""
    D = vol.shape[axis]

    all_feats = []

    # Prepare middle slices as PIL images
    slices = []
    for i in range(0, D):
        if axis == 0:  # [H, W], float32 [0,1]
            s = vol[i]
        elif axis == 1:
            s = vol[:, i, :]
        else:
            s = vol[:, :, i]

        s = (s * 255).astype(np.uint8)
        s = np.stack([s, s, s], axis=-1)  # [H, W, 3]

        slices.append(Image.fromarray(s))

    # Batch transform and forward
    for start in range(0, len(slices), batch_size):
        batch_pil = slices[start : start + batch_size]
        batch_tensors = torch.stack([transform(img) for img in batch_pil])
        batch_tensors = batch_tensors.to(DEVICE)

        with torch.no_grad():
            feats = model(batch_tensors)  # [B, feat_dim]

        all_feats.append(feats.cpu())

    return torch.cat(all_feats, dim=0)  # [D, feat_dim]


def aggregate_features(sf):
    """Aggregate slice-level features to volume-level."""
    mean_feat = sf.mean(dim=0).numpy()
    max_feat = sf.max(dim=0).values.numpy()

    # Stacked: interpolate to fixed depth
    sf_interp = sf.unsqueeze(0).permute(0, 2, 1)  # [1, feat_dim, D]
    sf_interp = F.interpolate(
        sf_interp, size=N_SLICES, mode="linear", align_corners=False
    )

    return mean_feat, max_feat


def find_nii_path(image_id, nii_base_path):
    """Find NIfTI file containing zero-padded image_id in its filename."""
    # Zero-pad to 6 digits (matching filename pattern)
    img_id_str = str(image_id).zfill(6)
    # List all .nii files in the directory
    for fname in os.listdir(nii_base_path):
        if fname.endswith(".nii.gz") and img_id_str in fname:
            return os.path.join(nii_base_path, fname)
    return None


def main():
    parser = argparse.ArgumentParser(description="Extract features from a single model")
    parser.add_argument(
        "--model", type=str, required=False, help="Model name to extract features from"
    )
    parser.add_argument(
        "--skip-existing", action="store_true", help="Skip if features already exist"
    )
    parser.add_argument(
        "--axis", type=int, required=False, help="Axis to slice the volume", default=1
    )
    args = parser.parse_args()

    # Validate model
    if args.model not in FE_MODELS:
        print(f"Error: Unknown model '{args.model}'")
        print(f"Available models: {list(FE_MODELS.keys())}")
        return

    print("=" * 60)
    print(f"Feature Extraction: {args.model} (device: {DEVICE})")
    print("=" * 60)

    start_time = time.time()

    # Load mapping file
    print(f"\nLoading mapping file: {MAPPING_FILE}")
    df = pd.read_csv(MAPPING_FILE)
    print(f"Total images in CSV: {len(df)}")

    # Remove rows with NaN labels
    df = df.dropna(subset=[LABEL_COL])
    print(f"After removing NaN labels: {len(df)} images")

    # Keep ALL volumes (no patient deduplication)
    print(f"Processing all {len(df)} volumes")

    # Get image_ids from mapping file
    image_ids = df["image_id"].tolist()

    # Find paths for all image_ids (returns None if not found)
    selected_files = [find_nii_path(img_id, NII_PATH) for img_id in image_ids]

    # Filter to only existing files (non-None paths)
    valid_selected = [f for f in selected_files if f is not None]
    print(f"Valid NIfTI files: {len(valid_selected)}")
    if len(valid_selected) == 0:
        print("ERROR: No valid files found!")
        return

    # Get valid indices to extract labels/patient_ids
    valid_indices = [i for i, f in enumerate(selected_files) if f is not None]
    patient_ids = df.iloc[valid_indices]["record_id"].values
    image_ids = df.iloc[valid_indices]["image_id"].values

    # Check if skip existing
    if args.skip_existing:
        model_short = args.model.replace(".", "_")
        feature_file = os.path.join(
            FEATURE_DIR, f"{model_short}_view{args.axis}_features_all.npz"
        )
        if os.path.exists(feature_file):
            print(f"\n*** Skipping {args.model} (features already exist) ***")
            return

    # Phase 1: Load all volumes into RAM
    print(f"\nLoading {len(valid_selected)} volumes into RAM...")
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=min(32, os.cpu_count() or 1)) as executor:
        volumes = list(executor.map(load_and_preprocess, valid_selected))

    print(f"Loaded {len(volumes)} volumes in {time.time() - t0:.2f}s")

    # Get model config
    model_name, model_provider, weights_path, feat_dim = FE_MODELS[args.model]

    # Phase 2: Extract features
    print(f"\n{'=' * 60}")
    print(f"Model: {args.model} ({model_name})")
    print("=" * 60)

    # Create model
    model, transform = create_model(args.model, model_name, weights_path, feat_dim)

    # Verify feature dim
    with torch.no_grad():
        test_input = torch.randn(
            1, *resolve_data_config(model.pretrained_cfg)["input_size"]
        ).to(DEVICE)
        actual_feat_dim = model(test_input).shape[1]
    print(f"Feature dimension: {actual_feat_dim}")

    # Extract features for all volumes
    print(f"Extracting features...")
    t0 = time.time()

    all_slice_features = []
    for vol in tqdm.tqdm(volumes):
        sf = extract_slice_features(
            vol, model, transform, batch_size=BATCH_SIZE, axis=args.axis
        )
        all_slice_features.append(sf)

    print(f"Feature extraction completed in {time.time() - t0:.2f}s")

    # Aggregate features
    print(f"Aggregating features...")

    mean_features = []
    max_features = []

    for sf in all_slice_features:
        mean_f, max_f = aggregate_features(sf)
        mean_features.append(mean_f)
        max_features.append(max_f)

    mean_features = np.stack(mean_features)
    max_features = np.stack(max_features)
    # Ragged: flat concat + offsets instead of np.stack
    lengths = np.array([sf.shape[0] for sf in all_slice_features])
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    stacked_features = (
        torch.cat(all_slice_features, dim=0).numpy().astype(np.float16)
    )  # [total_slices, 768]

    print(f"  mean: {mean_features.shape}")
    print(f"  max: {max_features.shape}")
    print(f"  stacked: {stacked_features.shape}")

    # Save features to disk
    os.makedirs(FEATURE_DIR, exist_ok=True)
    model_short = args.model.replace(".", "_")
    output_path = os.path.join(
        FEATURE_DIR, f"{model_short}_view{args.axis}_features_all.npz"
    )

    print(f"  stacked (flat): {stacked_features.shape}, offsets: {offsets.shape}")

    np.savez(
        output_path,
        mean=mean_features,
        max=max_features,
        stacked_flat=stacked_features,
        offsets=offsets,
        lengths=lengths,
        axis=args.axis,
        patient_ids=patient_ids,
        image_ids=image_ids,
    )
    print(f"  Saved features to {output_path}")

    # Clean up
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE.type == "mps":
        torch.mps.empty_cache()

    # Summary
    total_time = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"Feature extraction complete!")
    print(f"Total time: {total_time:.2f}s ({total_time / 60:.1f} min)")
    print(f"Features saved to: {FEATURE_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
