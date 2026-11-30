
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score

from src.utils import get_data_n_slices
from src.attention_mil.binary_attention_mil import BinaryAttentionMIL

def exclude_patient(valid_selected, labels, patient_ids, image_ids, exclude_id):
    mask = np.asarray(patient_ids).astype(str) != str(exclude_id)

    valid_selected = valid_selected[mask]
    labels = labels.iloc[mask].reset_index(drop=True)
    patient_ids = np.asarray(patient_ids)[mask]
    image_ids = np.asarray(image_ids)[mask]

    return valid_selected, labels, patient_ids, image_ids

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

def test(args):

    view = musa_to_view[args.musa]

    n_slices = musa_to_n[args.musa]

    feature_path = (
        "/dcai/projects/cu_0014/data/copl/ultrasound_ml/"
        f"preextracted_features/{args.feature_ex_model}"
        f"_view{view}_features_all.npz"
    )

    features, labels, patient_ids, image_ids = get_data_n_slices(
        feature_path,
        n_slices,
        development=False,
        which=args.which_slices,
        incl_dup="True"
    )

    print(f"Number of scans: {len(image_ids)}")
    print(f"Number of unique patients: {len(np.unique(patient_ids))}")

    if args.leave_out_patient_id != None:
        features, labels, patient_ids, image_ids = exclude_patient(features, labels, patient_ids, image_ids, args.leave_out_patient_id)
        print(f"Number of scans: {len(image_ids)}")
        print(f"Number of unique patients: {len(np.unique(patient_ids))}")

    X = np.asarray(features, dtype=np.float32)
    labels = labels[args.musa].to_numpy(dtype=np.float32)

    if X.ndim != 3:
        raise ValueError(f"Unexpected feature shape: {X.shape}")

    if not (
        len(X) == len(labels) == len(patient_ids) == len(image_ids)
    ):
        raise ValueError("Features, labels and IDs are not aligned.")

    if not np.isfinite(X).all() or not np.isfinite(labels).all():
        raise ValueError("Features or labels contain NaN/Inf.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary.")

    print(f"Test volumes: {len(labels)}")
    print(f"Positive rate: {labels.mean():.3f}")

    if len(np.unique(labels)) != 2:
        raise ValueError(
            "ROC AUC requires both positive and negative test samples."
        )

    # Create DataLoader
    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(labels)
    )

    test_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    # Load trained model
    device = torch.device("cuda")

    base_checkpoint = f"/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/masterthesis_silke/results/attention_mil/{args.feature_ex_model}/{args.musa}/{view}/{n_slices}_{args.which_slices}/hidden_dim_16"

    auc_scores = []
    all_predictions = []

    for i in range(1, 6):

        checkpoint = f"{base_checkpoint}/fold_{i}/best.ckpt"

        model = BinaryAttentionMIL.load_from_checkpoint(
            checkpoint,
            map_location=device
        )

        model = model.to(device)
        model.eval()

        # Predict probabilities
        probabilities = []

        with torch.inference_mode():
            for X_batch, _ in test_loader:
                X_batch = X_batch.to(device)

                logits, _ = model(X_batch)
                probs = torch.sigmoid(logits)

                probabilities.extend(
                    probs.reshape(-1).cpu().numpy()
                )

        fold_predictions = pd.DataFrame({
            "fold": i,
            "image_id": image_ids,
            "patient_id": patient_ids,
            "y_true": labels,
            "probability": probabilities
        })

        all_predictions.append(fold_predictions)

        # Calculate ROC AUC
        auc = roc_auc_score(labels, probabilities)
        auc_scores.append(auc)

    # Save results
    auc_scores = np.array(auc_scores)
    mean_auc = np.mean(auc_scores)
    std_auc = np.std(auc_scores, ddof=1)

    output_dir = Path(args.output_dir) / args.feature_ex_model / args.musa / str(view) / f"{n_slices}_{args.which_slices}"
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
        "fold": np.arange(1, 6),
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

    print(f"Results saved to: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--feature_ex_model",
        type=str,
        default="dinov3"
    )
    parser.add_argument(
        "--which_slices",
        type=str,
        default="middle"
    )
    parser.add_argument(
        "--musa",
        type=str,
        default="globular"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results_test/attention_mil"
    )
    parser.add_argument('--leave_out_patient_id', type=str, default=None)

    args = parser.parse_args()
    test(args)
