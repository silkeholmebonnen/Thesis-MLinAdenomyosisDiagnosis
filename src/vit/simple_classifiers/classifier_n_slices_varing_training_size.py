import argparse
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.utils import get_data_n_slices, get_feature_path

ALL_MUSA = [
    "myometrial cysts",
    "echogenic",
    "globular",
    "asymmetrical",
    "fan shaped",
    "irregular jz",
    "interupted jz",
]
SELECTED_MUSA = ["irregular jz", "globular"]


def plot_auc_vs_training_size(
    validation_auc_per_training_size,
    full_train_size,
    classification_model,
    feature_ex_model,
    musa_feature,
    feature_type,
):
    sizes = []
    means = []
    stds = []

    for i in range(4, -1, -1):
        key = "full" if i == 0 else f"halfed_{i}_times"

        aucs = validation_auc_per_training_size[key]

        sizes.append(full_train_size // (2**i))
        means.append(np.mean(aucs))
        stds.append(np.std(aucs) if len(aucs) > 1 else 0)

    plt.figure(figsize=(6, 4))

    plt.errorbar(
        sizes,
        means,
        yerr=stds,
        fmt="o-",
        capsize=0,
        linewidth=2,
        markersize=6,
        elinewidth=3,
    )

    plt.xlabel("Training set size (number of volumes)")
    plt.ylabel("Validation AUC")
    plt.title("Effect of training set size on performance")
    plt.xticks(sizes)
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    outdir = Path(
        f"results/training_size_experiment/"
        f"{classification_model}/{feature_ex_model}/"
        f"{musa_feature}/{feature_type}"
    )
    outdir.mkdir(parents=True, exist_ok=True)

    plt.savefig(outdir / "auc_vs_training_size.png", dpi=300)
    plt.close()


def store_posteriers(
    labels_validation,
    validation_posteriers,
    image_ids_validation,
    musa_feature,
    fold,
    classification_model,
    feature_ex_model,
    feature_type,
    train_size,
):

    validation_pos_and_labels = {}
    validation_pos_and_labels.update({"image_ids": image_ids_validation})
    validation_pos_and_labels.update({"true": labels_validation})
    validation_pos_and_labels.update({"predicted prob": validation_posteriers})
    outdir = Path(
        f"results/training_size_experiment/{classification_model}/{feature_ex_model}/{musa_feature}/{feature_type}/{train_size}/{fold}/validation/posterier"
    )
    outdir.mkdir(parents=True, exist_ok=True)
    validation_df = pd.DataFrame(validation_pos_and_labels)
    validation_df.to_csv(f"{outdir}/fold{fold}.csv")


def store_dev_metrics(res, classification_model, feature_ex_model, feature_type, musa):

    for size, auc_list in res.items():
        val_outdir = Path(
            f"results/training_size_experiment/{classification_model}/{feature_ex_model}/{musa}/{feature_type}/{size}/validation"
        )
        val_outdir.mkdir(parents=True, exist_ok=True)
        val = {"Mean AUC": [np.mean(auc_list)], "Std AUC": [np.std(auc_list)]}
        val_df = pd.DataFrame(val)
        val_df.to_csv(f"{val_outdir}/metrics.csv")


def run_cross_val(
    feature_ex_model,
    classification_model,
    features,
    labels,
    groups,
    image_ids,
    musa_feature,
    rf_n_estimators=100,
    rf_max_depth=10,
    store_pos=True,
    feature_type="independent",
    n=200,
):
    cv = StratifiedGroupKFold(shuffle=True, random_state=42, n_splits=5)
    if classification_model == "random_forest":
        model = RandomForestClassifier(
            class_weight="balanced", random_state=42, max_depth=rf_max_depth, n_jobs=32
        )
    else:
        model = LogisticRegression(class_weight="balanced", random_state=42, n_jobs=32)

    t0 = time.time()
    validation_auc_per_training_size = {}
    fold = 0
    labels = labels.to_numpy()

    train_i, validation_i = next(cv.split(features, labels, groups))

    if feature_type == "independent":
        training_set_size = len(train_i) / n
    else:
        training_set_size = len(train_i)

    size_full = {}
    size_full.update({"training_size": training_set_size})
    outdir = Path(
        f"results/training_size_experiment/{classification_model}/{feature_ex_model}/{musa_feature}/{feature_type}/full/validation"
    )
    outdir.mkdir(parents=True, exist_ok=True)
    size_full_df = pd.DataFrame([size_full])
    size_full_df.to_csv(f"{outdir}/full_training_size.csv", index=False)

    # all training
    features_train, features_validation = features[train_i], features[validation_i]
    labels_train, labels_validation = labels[train_i], labels[validation_i]
    image_ids_train, image_ids_validation = image_ids[train_i], image_ids[validation_i]

    model.fit(features_train, labels_train)

    validation_posteriers = model.predict_proba(features_validation)[:, 1]

    if store_pos:
        store_posteriers(
            labels_validation,
            validation_posteriers,
            image_ids_validation,
            musa_feature,
            fold,
            classification_model,
            feature_ex_model,
            feature_type,
            "full",
        )
        joblib.dump(
            model,
            f"results/training_size_experiment/{classification_model}/{feature_ex_model}/{musa_feature}/{feature_type}/full/{fold}/model.joblib",
        )

    if feature_type == "independent":
        validation_auc_per_training_size.update(
            {
                "full": [
                    roc_auc_score(
                        labels_validation.reshape(-1, n).mean(axis=1),
                        validation_posteriers.reshape(-1, n).mean(axis=1),
                    )
                ]
            }
        )
    else:
        validation_auc_per_training_size.update(
            {"full": [roc_auc_score(labels_validation, validation_posteriers)]}
        )

    fold += 1

    for j in range(5):
        train_i_permuted = np.random.permutation(train_i)

        features_train, features_validation = (
            features[train_i_permuted],
            features[validation_i],
        )
        labels_train, labels_validation = labels[train_i_permuted], labels[validation_i]
        image_ids_train, image_ids_validation = (
            image_ids[train_i_permuted],
            image_ids[validation_i],
        )

        for i in range(4):
            size = f"halfed_{i + 1}_times"

            # half training
            features_train = features_train[: len(features_train) // 2]
            labels_train = labels_train[: len(labels_train) // 2]
            image_ids_train = image_ids_train[: len(image_ids_train) // 2]

            model.fit(features_train, labels_train)

            validation_posteriers = model.predict_proba(features_validation)[:, 1]

            if feature_type == "independent":
                roc = roc_auc_score(
                    labels_validation.reshape(-1, n).mean(axis=1),
                    validation_posteriers.reshape(-1, n).mean(axis=1),
                )
            else:
                roc = roc_auc_score(labels_validation, validation_posteriers)

            if store_pos:
                store_posteriers(
                    labels_validation,
                    validation_posteriers,
                    image_ids_validation,
                    musa_feature,
                    fold,
                    classification_model,
                    feature_ex_model,
                    feature_type,
                    size,
                )
                joblib.dump(
                    model,
                    f"results/training_size_experiment/{classification_model}/{feature_ex_model}/{musa_feature}/{feature_type}/model.joblib",
                )

            roc_list = validation_auc_per_training_size.get(size, [])
            roc_list.append(roc)

            validation_auc_per_training_size.update({size: roc_list})

        fold += 1

    # store mean auc and std auc per size
    store_dev_metrics(
        validation_auc_per_training_size,
        classification_model,
        feature_ex_model,
        feature_type,
        musa_feature,
    )

    plot_auc_vs_training_size(
        validation_auc_per_training_size,
        full_train_size=training_set_size,
        classification_model=classification_model,
        feature_ex_model=feature_ex_model,
        musa_feature=musa_feature,
        feature_type=feature_type,
    )
    print("\n------------------------------")
    print(f"Trained model in {time.time() - t0:.2f}s")
    print(f"Musa feature: {musa_feature}")


def train_classifier(
    feature_type,
    musa_feature,
    classification_model,
    feature_ex_model,
    view,
    rf_max_depth=15,
    store_metrics=True,
    store_posteriers=True,
    store_meta=True,
    hospital="all",
    n=200,
):
    feature_path = get_feature_path(feature_ex_model, view)
    features, labels, patient_ids, image_ids = get_data_n_slices(feature_path, n)

    if feature_type == "mean":
        features = features.mean(axis=1)
    elif feature_type == "max":
        features = features.max(axis=1)
    else:
        entries = features.shape[0]
        features = np.reshape(features, (entries * n, 768))
        patient_ids = np.repeat(patient_ids, n)
        image_ids = np.repeat(image_ids, n)
        labels = labels.iloc[np.repeat(np.arange(len(labels)), n)]

    print(f"features shape: {features.shape}")

    print(f"Feature extraction model: {feature_ex_model}")
    print(f"Classification model: {classification_model}")
    print(f"Feature type: {feature_type}")
    print(f"View: {view}")
    print(f"Hospital: {hospital}")
    print(f"Feature path: {feature_path}")
    print(f"Number of slices: {n}")

    results_per_musa_feature = {}

    labels = labels[musa_feature]
    run_cross_val(
        feature_ex_model,
        classification_model,
        features,
        labels,
        patient_ids,
        image_ids,
        musa_feature=musa_feature,
        rf_max_depth=rf_max_depth,
        store_pos=store_posteriers,
        feature_type=feature_type,
        n=n,
    )

    return results_per_musa_feature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--feature_ex_model",
        type=str,
        required=True,
        help="Model name to extract features from (usf-mae,dinov3)",
    )
    parser.add_argument(
        "--musa_feature",
        type=str,
        required=True,
        help="Musa feature to predict, or all, or selected",
    )
    parser.add_argument(
        "--feature_type", type=str, required=True, help="stacked, mean, max, stack10"
    )
    parser.add_argument(
        "--classification_model",
        type=str,
        required=True,
        help="random_forest, logistic_regression",
    )
    parser.add_argument("--view", type=int, default=1, help="0,1,2")
    parser.add_argument(
        "--hospital", type=str, default="all", help="hvidovre, hillerd, herlev, odense"
    )
    parser.add_argument("--n_slices", type=int, default=200)
    args = parser.parse_args()

    train_classifier(
        args.feature_type,
        args.musa_feature,
        args.classification_model,
        args.feature_ex_model,
        args.view,
        hospital=args.hospital,
        n=args.n_slices,
    )


if __name__ == "__main__":
    main()
