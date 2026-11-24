import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn.functional as F
import pytorch_lightning as pl

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

from src.resnet.train import train_model

from src.utils import get_data_paths
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

IMAGE_SIZE = (365, 290, 185)

# ------------------------------------
# Data loading
# ------------------------------------

def load_and_preprocess2(filepath):
    """Load NIfTI and preprocess: crop + z score normalize."""
    vol = nib.load(str(filepath)).get_fdata().astype(np.float32)

    # Crop foreground (non-zero bounding box + 5 voxel margin)
    nonzero = np.argwhere(vol > 0)

    mins = np.maximum(nonzero.min(axis=0) - 5, 0)
    maxs = np.minimum(nonzero.max(axis=0) + 6, vol.shape)

    vol = vol[
        mins[0]:maxs[0],
        mins[1]:maxs[1],
        mins[2]:maxs[2]
    ]

    # Percentile normalize to [0, 1]
    foreground_mask = vol > 0
    foreground = vol[foreground_mask]

    mean = foreground.mean()
    std = foreground.std()

    vol = np.zeros_like(vol, dtype=np.float32)

    if std > 1e-8:
        vol[foreground_mask] = (foreground - mean) / std

    vol = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)

    vol = F.interpolate(
        vol,
        size=IMAGE_SIZE,
        mode="trilinear",
        align_corners=False
    )

    return vol.squeeze(0)

def load_and_preprocess(filepath):
    """Load NIfTI and preprocess: crop + percentile normalize."""
    vol = nib.load(str(filepath)).get_fdata().astype(np.float32)

    # Crop foreground (non-zero bounding box + 5 voxel margin)
    nonzero = np.argwhere(vol > 0)

    mins = np.maximum(nonzero.min(axis=0) - 5, 0)
    maxs = np.minimum(nonzero.max(axis=0) + 6, vol.shape)

    vol = vol[
        mins[0]:maxs[0],
        mins[1]:maxs[1],
        mins[2]:maxs[2]
    ]

    # Percentile normalize to [0, 1]
    foreground = vol[vol > 0]
    p1, p99 = np.percentile(foreground, [1, 99])

    vol = np.clip(
        (vol - p1) / (p99 - p1 + 1e-8),
        0, 1
    )

    vol = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)

    vol = F.interpolate(
        vol,
        size=IMAGE_SIZE,
        mode="trilinear",
        align_corners=False
    )

    return vol.squeeze(0)

# ------------------------------------
# Prediction
# ------------------------------------

@torch.no_grad()
def predict(model, loader):
    model = model.to("cuda")
    model.eval()

    probabilities = []
    labels = []

    for X, y in loader:
        X = X.to("cuda")

        logits = model(X)
        probs = torch.sigmoid(logits)

        probabilities.extend(
            probs.reshape(-1).cpu().numpy()
        )

        labels.extend(
            y.reshape(-1).cpu().numpy()
        )

    return np.array(labels), np.array(probabilities)


# ------------------------------------
# Cross-validation
# ------------------------------------

def cross_validate(
    filepaths,
    labels,
    patient_ids,
    image_ids,
    n_folds=5,
    batch_size=2,
    lr=1e-4,
    epochs=100,
    patience=15,
    weight_decay=1e-3,
    output_dir="results/resnet_3d",
    random_state=42,
    pretrained_model="resnet_18"
):
    pl.seed_everything(random_state, workers=True)

    filepaths = np.asarray(filepaths)
    labels = np.asarray(labels, dtype=int).reshape(-1)
    patient_ids = np.asarray(patient_ids)
    image_ids = np.asarray(image_ids)

    start_time = time.time()

    with ProcessPoolExecutor(max_workers=32) as executor:
        volumes = list(executor.map(load_and_preprocess, filepaths))

    volumes = torch.stack(volumes)
    
    print(f"Loaded {len(volumes)} volumes in {time.time() - start_time:.2f}s")

    assert len(filepaths) == len(labels) == len(patient_ids) == len(volumes)
    assert set(np.unique(labels)).issubset({0, 1})

    cv = StratifiedGroupKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=random_state
    )

    auc_scores = []
    all_predictions = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(filepaths, labels, groups=patient_ids),
        start=1
    ):
        print(f"\n========== Fold {fold}/{n_folds} ==========")
        start_fold_time = time.time()

        train_dataset = TensorDataset(
            volumes[train_idx],
            torch.tensor(labels[train_idx], dtype=torch.float32).unsqueeze(1)
        )

        val_dataset = TensorDataset(
            volumes[val_idx],
            torch.tensor(labels[val_idx], dtype=torch.float32).unsqueeze(1)
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True
        )

        # Class imbalance
        n_pos = np.sum(labels[train_idx] == 1)
        n_neg = np.sum(labels[train_idx] == 0)

        pos_weight = n_neg / n_pos

        print(f"Training volumes: {len(train_idx)}")
        print(f"Validation volumes: {len(val_idx)}")
        print(f"pos_weight: {pos_weight:.2f}")

        fold_dir = Path(output_dir) / f"fold_{fold}"

        # Train using train.py
        model = train_model(
            train_loader=train_loader,
            val_loader=val_loader,
            lr=lr,
            epochs=epochs,
            patience=patience,
            pos_weight=pos_weight,
            weight_decay=weight_decay,
            output_dir=fold_dir,
            pretrained_model=pretrained_model
        )

        # Evaluate on validation fold
        y_true, y_prob = predict(model, val_loader)

        fold_predictions = pd.DataFrame({
            "fold": fold,
            "image_id": image_ids[val_idx],
            "patient_id": patient_ids[val_idx],
            "y_true": y_true,
            "probability": y_prob
        })

        all_predictions.append(fold_predictions)

        auc = roc_auc_score(y_true, y_prob)
        auc_scores.append(auc)

        print(f"Fold {fold} ROC AUC: {auc:.4f}")
        print(f"Fold {fold} took {time.time() - start_fold_time:.2f}s")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    auc_scores = np.array(auc_scores)
    mean_auc = np.mean(auc_scores)
    std_auc = np.std(auc_scores, ddof=1)

    print("\n========== Cross-validation results ==========")
    print(f"ROC AUC: {mean_auc:.4f} ± {std_auc:.4f}")
    print(f"Cross validatio took {time.time() - start_time:.2f}s")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save posterior probabilities
    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )
    predictions_df.to_csv(
        output_dir / f"cv_predictions.csv",
        index=False
    )

    auc_df = pd.DataFrame({
        "fold": np.arange(1, n_folds + 1),
        "roc_auc": auc_scores
    })
    auc_df.to_csv(
        output_dir / f"fold_results.csv",
        index=False
    )

    pd.DataFrame([{
        "mean_roc_auc": mean_auc,
        "std_roc_auc": std_auc
    }]).to_csv(output_dir / "cv_summary.csv", index=False)

    return mean_auc, std_auc, auc_scores


# ------------------------------------
# Main
# ------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--musa_feature", default="globular"
    )
    parser.add_argument(
        "--batch_size", type=int, default=8
    )
    parser.add_argument(
        "--epochs", type=int, default=100
    )
    parser.add_argument(
        "--patience", type=int, default=15
    )
    parser.add_argument(
        "--lr", type=str, default="1e-4"
    )
    parser.add_argument(
        "--weight_decay",
        default=1e-2
    )
    parser.add_argument(
        "--pretrained_model",
        default="resnet_18"
    )
   

    args = parser.parse_args()

    image_ids, patient_ids, labels, valid_selected = get_data_paths()

    musa_feature = args.musa_feature

    y = labels[musa_feature]

    mean_auc, std_auc, scores = cross_validate(
        filepaths=valid_selected,
        labels=y,
        patient_ids=patient_ids,
        image_ids=image_ids,
        n_folds=5,
        batch_size=args.batch_size,
        lr=float(args.lr),
        epochs=args.epochs,
        patience=args.patience,
        weight_decay=args.weight_decay,
        output_dir=f"results/resnet_3d/{musa_feature}/{args.pretrained_model}/size_avg/lr_{args.lr}",
        pretrained_model=args.pretrained_model
    )


if __name__ == "__main__":
    main()