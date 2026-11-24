
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score

from src.utils import get_data_paths
from src.resnet.resnet import Ultrasound3DCNN
from src.resnet.cross_validate import load_and_preprocess
from concurrent.futures import ProcessPoolExecutor
import argparse
import time

def exclude_patient(valid_selected, labels, patient_ids, image_ids, exclude_id):
    mask = np.asarray(patient_ids).astype(str) != str(exclude_id)

    valid_selected = valid_selected[mask]
    labels = labels.iloc[mask].reset_index(drop=True)
    patient_ids = np.asarray(patient_ids)[mask]
    image_ids = np.asarray(image_ids)[mask]

    return valid_selected, labels, patient_ids, image_ids



def test(args):
    # Load held-out test data

    image_ids, patient_ids, labels, valid_selected = get_data_paths(development=False)

    print(f"Number of scans: {len(image_ids)}")
    print(f"Number of unique patients: {len(np.unique(patient_ids))}")

    if args.leave_out_patient_id != None:
        valid_selected, labels, patient_ids, image_ids = exclude_patient(valid_selected, labels, patient_ids, image_ids, args.leave_out_patient_id)
        print(f"Number of scans: {len(image_ids)}")
        print(f"Number of unique patients: {len(np.unique(patient_ids))}")

    labels = labels[args.musa]

    print(f"len of labels: {len(labels)}")
    print(f"len of patient ids: {len(patient_ids)}")
    print(f"len of image ids: {len(image_ids)}")

    valid_selected = np.asarray(valid_selected)
    labels = np.asarray(labels, dtype=int).reshape(-1)
    patient_ids = np.asarray(patient_ids)
    image_ids = np.asarray(image_ids)

    print(f"len of labels: {len(labels)}")
    print(f"len of patient ids: {len(patient_ids)}")
    print(f"len of image ids: {len(image_ids)}")
    start_time = time.time()

    with ProcessPoolExecutor(max_workers=32) as executor:
        volumes = list(executor.map(load_and_preprocess, valid_selected))

    volumes = torch.stack(volumes)
    
    print(f"Loaded {len(volumes)} volumes in {time.time() - start_time:.2f}s")

    if not (
        len(volumes) == len(labels) == len(patient_ids) == len(image_ids)
    ):
        raise ValueError("Features, labels and IDs are not aligned.")

    if not np.isfinite(volumes).all() or not np.isfinite(labels).all():
        raise ValueError("Features or labels contain NaN/Inf.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary.")

    print(f"Test volumes: {len(labels)}")
    print(f"Positive rate: {labels.mean():.3f}")

    if len(np.unique(labels)) != 2:
        raise ValueError(
            "ROC AUC requires both positive and negative test samples."
        )

    test_dataset = TensorDataset(
        volumes,
        torch.tensor(labels, dtype=torch.float32).unsqueeze(1)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    auc_scores = []
    all_predictions = []

    # Load trained model
    device = torch.device("cuda")

    base_checkpoint = f"/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/masterthesis_silke/results/resnet_3d/{args.musa}/{args.resnet_model}/lr_1e-4/"

    for fold in range(1, 6):
        checkpoint = base_checkpoint + f"fold_{fold}/best.ckpt"
        model = Ultrasound3DCNN.load_from_checkpoint(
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

                logits = model(X_batch)
                probs = torch.sigmoid(logits.reshape(-1))

                probabilities.append(probs.cpu().numpy())

        probabilities = np.concatenate(probabilities)

        fold_predictions = pd.DataFrame({
            "fold": fold,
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

    output_dir = Path(args.output_dir) / args.musa

    if args.leave_out_patient_id != None:
        output_dir = Path(args.output_dir) / f"{args.musa}_leave_out_{args.leave_out_patient_id}"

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
        "--musa",
        type=str,
        default="globular"
    )
    parser.add_argument(
        "--resnet_model",
        type=str,
        required=True
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results_test_cleaned/resnet"
    )
    parser.add_argument('--leave_out_patient_id', type=str, default=None)

    args = parser.parse_args()
    test(args)
