
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import pytorch_lightning as pl
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

from src.utils import get_data_n_slices
from src.attention_mil.train import train_model


def make_loader(X, y, batch_size, shuffle):
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32)
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=30
    )


def predict(model, loader):

    model = model.to("cuda")
    model.eval()

    probabilities = []
    attention_weights = []

    with torch.no_grad():
        for X, _ in loader:
            X = X.to("cuda")

            logits, weights = model(X)
            probs = torch.sigmoid(logits)

            probabilities.extend(
                probs.reshape(-1).cpu().numpy()
            )
            attention_weights.extend(
                weights.cpu().numpy()
            )

    return np.array(probabilities), np.array(attention_weights)

musa_to_view = {
    "asymmetrical": 1, 
    "echogenic": 2, 
    "fan shaped": 1, 
    "globular": 1,
    "interupted jz": 2,
    "irregular jz": 2, 
    "myometrial cysts": 1
}

musa_to_n = {
    "asymmetrical": 100, 
    "echogenic": 200, 
    "fan shaped": 200, 
    "globular": 300,
    "interupted jz": 100,
    "irregular jz": 300, 
    "myometrial cysts": 100,
}

def cross_validate(args):
    pl.seed_everything(args.seed, workers=True)

    view = musa_to_view[args.musa_feature]

    n_slices = musa_to_n[args.musa_feature]

    # Load features
    feature_path = (
        "/dcai/projects/cu_0014/data/copl/ultrasound_ml/"
        f"preextracted_features/{args.feature_ex_model}"
        f"_view{view}_features_all.npz"
    )

    features, labels, patient_ids, image_ids = get_data_n_slices(
        feature_path,
        n_slices,
        which=args.which_slices
    )

    X = np.asarray(features, dtype=np.float32)
    y = labels[args.musa_feature].to_numpy(dtype=np.float32)
    patient_ids = np.asarray(patient_ids)
    image_ids = np.asarray(image_ids)

    # Patient-level stratified cross-validation
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=args.seed
    )

    output_dir = (
        Path(args.output_dir)
        / args.feature_ex_model
        / args.musa_feature
        / str(view)
        / f"{n_slices}_{args.which_slices}"
        / f"hidden_dim_{args.hidden_dim}"
    )

    auc_scores = []
    predictions = []

    print(f"Musa: {args.musa_feature}")
    print(f"Number of slices: {n_slices}")
    print(f"Which slices: {args.which_slices}")
    print(f"Feature ex model: {args.feature_ex_model}")

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y, groups=patient_ids),
        start=1
    ):
        print(f"\nFold {fold}/5")

        pl.seed_everything(args.seed + fold, workers=True)

        # Training and validation data
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        assert set(patient_ids[train_idx]).isdisjoint(
            set(patient_ids[val_idx])
        )

        # Calculate weight from training fold only
        n_positive = np.sum(y_train == 1)
        n_negative = np.sum(y_train == 0)

        pos_weight = (
            float(n_negative / n_positive)
            if args.weighted else 1.0
        )

        train_loader = make_loader(
            X_train, y_train, args.batch_size, True
        )
        val_loader = make_loader(
            X_val, y_val, args.batch_size, False
        )

        # Reuse train_model() from train.py
        model = train_model(
            train_loader=train_loader,
            val_loader=val_loader,
            input_dim=X.shape[-1],
            hidden_dim=args.hidden_dim,
            lr=args.lr,
            epochs=args.epochs,
            patience=args.patience,
            pos_weight=pos_weight,
            output_dir=output_dir / f"fold_{fold}",
            weight_decay=float(args.weight_decay)
        )

        # Evaluate on validation fold
        probabilities, weights = predict(model, val_loader)

        print(weights.shape)

        # Get attention weights for first volume
        attention = weights[0].squeeze()

        # Plot
        plt.figure(figsize=(10, 4))
        plt.plot(np.arange(len(attention)), attention)

        plt.xlabel("Slice index")
        plt.ylabel("Attention weight")
        plt.title(f"Attention weights, pred prob {probabilities[0]}, true label {y_val[0]}, img_id {image_ids[0]}")
        plt.grid(alpha=0.3)
        plt.savefig(output_dir / f"fold_{fold}/first_volume_attention.png")
        plt.close()

        auc = roc_auc_score(y_val, probabilities)
        auc_scores.append(auc)

        print(f"Fold {fold} ROC AUC: {auc:.4f}")

        predictions.append(pd.DataFrame({
            "fold": fold,
            "image_id": image_ids[val_idx],
            "patient_id": patient_ids[val_idx],
            "y_true": y_val.astype(int),
            "probability": probabilities
        }))

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Calculate mean and standard deviation
    mean_auc = np.mean(auc_scores)
    std_auc = np.std(auc_scores, ddof=1)

    print("\nCross-validation results")
    print(f"ROC AUC: {mean_auc:.4f} ± {std_auc:.4f}")

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "fold": range(1, 6),
        "roc_auc": auc_scores
    }).to_csv(output_dir / "fold_results.csv", index=False)

    pd.DataFrame([{
        "mean_roc_auc": mean_auc,
        "std_roc_auc": std_auc
    }]).to_csv(output_dir / "cv_summary.csv", index=False)

    pd.concat(
        predictions, ignore_index=True
    ).to_csv(output_dir / "cv_predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--feature_ex_model", default="dinov3"
    )
    parser.add_argument(
        "--n_slices", type=int, default=200
    )
    parser.add_argument(
        "--which_slices", default="middle"
    )
    parser.add_argument(
        "--view", type=int, default=1
    )
    parser.add_argument(
        "--musa_feature", default="globular"
    )
    parser.add_argument(
        "--batch_size", type=int, default=16
    )
    parser.add_argument(
        "--epochs", type=int, default=100
    )
    parser.add_argument(
        "--patience", type=int, default=15
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4
    )
    parser.add_argument(
        "--hidden_dim", type=int, default=128
    )
    parser.add_argument(
        "--seed", type=int, default=42
    )
    parser.add_argument(
        "--weighted",
        action=argparse.BooleanOptionalAction,
        default=True
    )
    parser.add_argument(
        "--output_dir",
        default="results/attention_mil"
    )
    parser.add_argument(
        "--weight_decay",
        default=1e-2
    )

    args = parser.parse_args()
    cross_validate(args)
