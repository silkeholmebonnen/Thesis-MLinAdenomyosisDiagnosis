import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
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


def store_posteriers(
    out_dir,
    labels_validation,
    validation_posteriers,
    labels_train,
    train_posteriers,
    image_ids_validation,
    image_ids_train,
    fold,
):

    validation_pos_and_labels = {}
    validation_pos_and_labels.update({"image_ids": image_ids_validation})
    validation_pos_and_labels.update({"true": labels_validation})
    validation_pos_and_labels.update({"predicted prob": validation_posteriers})
    outdir = Path(f"{out_dir}/{fold}/validation/posterier")
    outdir.mkdir(parents=True, exist_ok=True)
    validation_df = pd.DataFrame(validation_pos_and_labels)
    validation_df.to_csv(f"{outdir}/fold{fold}.csv")

    train_pos_and_labels = {}
    train_pos_and_labels.update({"image_ids": image_ids_train})
    train_pos_and_labels.update({"true": labels_train})
    train_pos_and_labels.update({"predicted prob": train_posteriers})
    outdir = Path(f"{out_dir}/{fold}/train/posterier")
    outdir.mkdir(parents=True, exist_ok=True)
    train_df = pd.DataFrame(train_pos_and_labels)
    train_df.to_csv(f"{outdir}/fold{fold}.csv")


def store_dev_metrics(out_dir, res):

    for metrics in res.values():
        (
            validation_auc_per_fold,
            train_auc_per_fold,
            validation_brier_per_fold,
            train_brier_per_fold,
        ) = metrics
        val_outdir = Path(f"{out_dir}/validation")
        val_outdir.mkdir(parents=True, exist_ok=True)
        val = {
            "Mean AUC": [np.mean(validation_auc_per_fold)],
            "Std AUC": [np.std(validation_auc_per_fold)],
            "Mean brier": [np.mean(validation_brier_per_fold)],
            "Std brier": [np.std(validation_brier_per_fold)],
        }
        train_df = pd.DataFrame(val)
        train_df.to_csv(f"{val_outdir}/metrics.csv")

        train_outdir = Path(f"{out_dir}/train")
        train_outdir.mkdir(parents=True, exist_ok=True)
        train = {
            "Mean AUC": [np.mean(train_auc_per_fold)],
            "Std AUC": [np.std(train_auc_per_fold)],
            "Mean brier": [np.mean(train_brier_per_fold)],
            "Std brier": [np.std(train_brier_per_fold)],
        }
        train_df = pd.DataFrame(train)
        train_df.to_csv(f"{train_outdir}/metrics.csv")


def store_meta_data(
    out_dir,
    feature_ex_model,
    classification_model,
    feature_type,
    view,
    hospital,
    musa,
    rf_max_depth=None,
):

    outdir = Path(out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(f"{outdir}/meta_data.txt", "w") as f:
        f.write(f"Feature extraction model: {feature_ex_model}\n")
        f.write(f"Classification model: {classification_model}\n")
        f.write(f"Feature type: {feature_type}\n")
        f.write(f"View: {view}\n")
        f.write(f"Hospital: {hospital}\n")
        f.write(f"MUSA: {musa}\n")
        if classification_model == "random_forest":
            f.write(f"Max depth: {rf_max_depth}")


def include_data_from_hospital(hospital, features, labels, patient_ids, image_ids):
    # Hospital metadata only exists for the thesis data, not for the demo data
    if hospital == "all":
        return features, labels, patient_ids, image_ids

    meta_data_path = "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/masterthesis_silke/data/meta_data.tsv"
    meta_data_df = pd.read_csv(meta_data_path, sep="\t")

    if hospital.startswith("exclude_"):
        _, hospital = hospital.split("_")
        hosp = meta_data_df[meta_data_df["redcap_data_access_group"] != hospital]
        hosp_patient_ids = hosp["record_id"]
        is_from_hosp = np.isin(patient_ids, hosp_patient_ids)
        features = features[is_from_hosp]
        labels = labels[is_from_hosp]
        patient_ids = patient_ids[is_from_hosp]
        image_ids = image_ids[is_from_hosp]

    elif hospital != "all":
        hosp = meta_data_df[meta_data_df["redcap_data_access_group"] == hospital]
        hosp_patient_ids = hosp["record_id"]
        is_from_hosp = np.isin(patient_ids, hosp_patient_ids)
        features = features[is_from_hosp]
        labels = labels[is_from_hosp]
        patient_ids = patient_ids[is_from_hosp]
        image_ids = image_ids[is_from_hosp]

    return features, labels, patient_ids, image_ids


def run_cross_val(
    out_dir,
    feature_ex_model,
    classification_model,
    features,
    labels,
    groups,
    image_ids,
    musa_feature,
    rf_max_depth,
    rf_min_sample_leaf,
    log_res_c,
    store_pos=True,
    feature_type="independent",
    n=200,
):
    cv = StratifiedGroupKFold(shuffle=True, random_state=42)
    if classification_model == "random_forest":
        model = RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            max_depth=rf_max_depth,
            n_jobs=32,
            min_samples_leaf=rf_min_sample_leaf,
        )
    else:
        model = LogisticRegression(
            class_weight="balanced", random_state=42, n_jobs=32, C=log_res_c
        )

    t0 = time.time()
    validation_auc_per_fold = []
    train_auc_per_fold = []
    validation_brier_per_fold = []
    train_brier_per_fold = []
    labels = labels.to_numpy()

    for fold, (train_i, validation_i) in enumerate(cv.split(features, labels, groups)):
        features_train, features_validation = features[train_i], features[validation_i]
        labels_train, labels_validation = labels[train_i], labels[validation_i]
        image_ids_train, image_ids_validation = (
            image_ids[train_i],
            image_ids[validation_i],
        )

        model.fit(features_train, labels_train)

        validation_posteriers = model.predict_proba(features_validation)[:, 1]
        train_posteriers = model.predict_proba(features_train)[:, 1]

        if store_pos:
            store_posteriers(
                out_dir,
                labels_validation,
                validation_posteriers,
                labels_train,
                train_posteriers,
                image_ids_validation,
                image_ids_train,
                fold,
            )
            joblib.dump(model, f"{out_dir}/{fold}/model.joblib")

        if feature_type == "independent":
            validation_posteriers = validation_posteriers.reshape(-1, n).mean(axis=1)
            train_posteriers = train_posteriers.reshape(-1, n).mean(axis=1)
            labels_validation = labels_validation.reshape(-1, n).mean(axis=1)
            labels_train = labels_train.reshape(-1, n).mean(axis=1)

        validation_auc_per_fold.append(
            roc_auc_score(labels_validation, validation_posteriers)
        )
        validation_brier_per_fold.append(
            brier_score_loss(labels_validation, validation_posteriers)
        )
        train_auc_per_fold.append(roc_auc_score(labels_train, train_posteriers))
        train_brier_per_fold.append(brier_score_loss(labels_train, train_posteriers))

    print("\n------------------------------")
    print(f"Trained model in {time.time() - t0:.2f}s")
    print(f"Musa feature: {musa_feature}")
    print(
        f"validation AUC: {np.mean(validation_auc_per_fold):.4f} ({np.std(validation_auc_per_fold):.4f})"
    )
    print(
        f"train AUC: {np.mean(train_auc_per_fold):.4f} ({np.std(train_auc_per_fold):.4f})"
    )
    print(
        f"validation brier loss: {np.mean(validation_brier_per_fold):.4f} ({np.std(validation_brier_per_fold):.4f})"
    )
    print(
        f"train brier loss: {np.mean(train_brier_per_fold):.4f} ({np.std(train_brier_per_fold):.4f})"
    )

    return (
        validation_auc_per_fold,
        train_auc_per_fold,
        validation_brier_per_fold,
        train_brier_per_fold,
    )


def train_classifier(
    feature_type,
    musa_feature,
    classification_model,
    feature_ex_model,
    view,
    rf_max_depth,
    rf_min_sample_leaf,
    log_res_c,
    store_metrics=True,
    store_posteriers=True,
    store_meta=True,
    hospital="all",
    n=200,
    which_slices="middle",
):
    feature_path = get_feature_path(feature_ex_model, view)
    features, labels, patient_ids, image_ids = get_data_n_slices(
        feature_path, n, which=which_slices
    )
    features, labels, patient_ids, image_ids = include_data_from_hospital(
        hospital, features, labels, patient_ids, image_ids
    )

    print(f"Number of images: {len(image_ids)}")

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

    print(f"Feature extraction model: {feature_ex_model}")
    print(f"Classification model: {classification_model}")
    print(f"Feature type: {feature_type}")
    print(f"View: {view}")
    print(f"Hospital: {hospital}")
    print(f"Feature path: {feature_path}")
    print(f"Number of slices: {n}")

    out_dir = f"results/{classification_model}/{feature_ex_model}/{musa_feature}/{feature_type}/view_{view}/hospital_{hospital}/{n}_{which_slices}_slices_with_hyper_tuning"
    # out_dir = f"results/{classification_model}/{feature_ex_model}/{musa_feature}/{feature_type}/view_{view}/{n}_{which_slices}_slices"

    if store_meta:
        store_meta_data(
            out_dir,
            feature_ex_model,
            classification_model,
            feature_type,
            view,
            hospital,
            musa_feature,
            rf_max_depth,
        )

    results_per_musa_feature = {}
    if musa_feature == "all":
        for m in ALL_MUSA:
            l = labels[m]
            res = run_cross_val(
                out_dir,
                feature_ex_model,
                classification_model,
                features,
                l,
                patient_ids,
                image_ids,
                m,
                rf_max_depth,
                rf_min_sample_leaf,
                log_res_c,
                store_pos=store_posteriers,
                feature_type=feature_type,
                n=n,
            )
            results_per_musa_feature.update({m: res})
    elif musa_feature == "selected":
        for m in SELECTED_MUSA:
            l = labels[m]
            res = run_cross_val(
                out_dir,
                feature_ex_model,
                classification_model,
                features,
                l,
                patient_ids,
                image_ids,
                m,
                rf_max_depth,
                rf_min_sample_leaf,
                log_res_c,
                store_pos=store_posteriers,
                feature_type=feature_type,
                n=n,
            )
            results_per_musa_feature.update({m: res})
    else:
        labels = labels[musa_feature]
        res = run_cross_val(
            out_dir,
            feature_ex_model,
            classification_model,
            features,
            labels,
            patient_ids,
            image_ids,
            musa_feature,
            rf_max_depth,
            rf_min_sample_leaf,
            log_res_c,
            store_pos=store_posteriers,
            feature_type=feature_type,
            n=n,
        )
        results_per_musa_feature.update({musa_feature: res})

    if store_metrics:
        store_dev_metrics(out_dir, results_per_musa_feature)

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
        "--feature_type", type=str, required=True, help="independent, mean, max"
    )
    parser.add_argument(
        "--classification_model",
        type=str,
        required=True,
        help="random_forest, logistic_regression",
    )
    parser.add_argument(
        "--hospital", type=str, default="all", help="hvidovre, hillerd, herlev, odense"
    )
    args = parser.parse_args()

    musa_to_view = {
        "asymmetrical": 1,
        "echogenic": 2,
        "fan shaped": 1,
        "globular": 1,
        "interupted jz": 2,
        "irregular jz": 2,
        "myometrial cysts": 1,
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

    musa_feature_type_to_log_res_c = {
        "asymmetrical": {"independent": 0.1, "max": 1, "mean": 1},
        "echogenic": {"independent": 0.1, "max": 0.1, "mean": 10},
        "fan shaped": {"independent": 100, "max": 0.1, "mean": 0.1},
        "globular": {"independent": 0.001, "max": 1, "mean": 1},
        "interupted jz": {"independent": 0.1, "max": 1, "mean": 10},
        "irregular jz": {"independent": 0.01, "max": 0.1, "mean": 1},
        "myometrial cysts": {"independent": 0.1, "max": 0.1, "mean": 10},
    }

    musa = args.musa_feature
    feature_type = args.feature_type

    train_classifier(
        feature_type,
        musa,
        args.classification_model,
        args.feature_ex_model,
        musa_to_view[musa],
        10,
        10,
        musa_feature_type_to_log_res_c[musa][feature_type],
        hospital=args.hospital,
        n=musa_to_n[musa],
        which_slices="middle",
    )


if __name__ == "__main__":
    main()
