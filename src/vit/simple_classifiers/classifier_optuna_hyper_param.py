import argparse
import json
from pathlib import Path

import numpy as np
import optuna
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


def objective(
    trial: optuna.Trial,
    feature_type,
    musa_feature,
    classification_model,
    feature_ex_model,
    view,
    n_slices,
    which_slices,
):
    cv = StratifiedGroupKFold(shuffle=True, random_state=42)
    if classification_model == "random_forest":
        rf_max_depth = trial.suggest_categorical(
            "rf_max_depth", [2, 4, 6, 8, 10, 12, 14, 16]
        )
        min_samples_leaf = trial.suggest_categorical(
            "min_samples_leaf", [10, 15, 20, 25, 30]
        )

        model = RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            max_depth=rf_max_depth,
            min_samples_leaf=min_samples_leaf,
            n_jobs=-1,
        )
    else:
        C = trial.suggest_categorical(
            "C", [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]
        )

        model = LogisticRegression(
            class_weight="balanced", random_state=42, C=C, max_iter=1000
        )

    feature_path = get_feature_path(feature_ex_model, view)
    features, labels, patient_ids, image_ids = get_data_n_slices(
        feature_path, n_slices, which=which_slices
    )

    if feature_type == "mean":
        features = features.mean(axis=1)
    elif feature_type == "max":
        features = features.max(axis=1)
    else:
        entries = features.shape[0]
        features = np.reshape(features, (entries * n_slices, 768))
        patient_ids = np.repeat(patient_ids, n_slices)
        image_ids = np.repeat(image_ids, n_slices)
        labels = labels.iloc[np.repeat(np.arange(len(labels)), n_slices)]
    labels = labels[musa_feature]

    validation_auc_per_fold = []
    labels = labels.to_numpy()

    for fold, (train_i, validation_i) in enumerate(
        cv.split(features, labels, patient_ids)
    ):
        features_train, features_validation = features[train_i], features[validation_i]
        labels_train, labels_validation = labels[train_i], labels[validation_i]

        model.fit(features_train, labels_train)

        validation_posteriers = model.predict_proba(features_validation)[:, 1]

        if feature_type == "independent":
            validation_posteriers = validation_posteriers.reshape(-1, n_slices).mean(
                axis=1
            )
            labels_validation = labels_validation.reshape(-1, n_slices).mean(axis=1)

        validation_auc_per_fold.append(
            roc_auc_score(labels_validation, validation_posteriers)
        )

    validation_auc_per_fold = np.array(validation_auc_per_fold)
    return validation_auc_per_fold.mean()


def save_res(
    musa,
    study,
    feature_type,
    view,
    n_slices,
    which_slices,
    feature_ex_model,
    classification_model,
):

    save_dir = (
        Path("results/hyper_param_tuning")
        / classification_model
        / feature_ex_model
        / musa
        / feature_type
        / f"view_{view}"
        / f"{n_slices}_{which_slices}"
    )

    save_dir.mkdir(parents=True, exist_ok=True)

    aucs = []
    for trial in study.trials:
        aucs.append(trial.value)

    aucs = np.array(aucs)

    results = {
        "best_auc": study.best_value,
        "best_params": json.dumps(study.best_params),
        "best_trial_number": study.best_trial.number,
        "n_trials": len(study.trials),
        "min_auc": float(np.min(aucs)),
        "median_auc": float(np.median(aucs)),
        "mean_auc": float(np.mean(aucs)),
        "q1_auc": float(np.quantile(aucs, 0.25)),
        "q3_auc": float(np.quantile(aucs, 0.75)),
    }

    df = pd.DataFrame([results])

    output_path = save_dir / "best_params.csv"
    df.to_csv(output_path, index=False)

    print(f"Results saved to: {output_path.resolve()}", flush=True)


def print_res(
    musa, study, n_slices, which_slices, feature_ex_model, classification_model
):
    print(f"MUSA feature: {musa}")
    print(f"n_slices: {n_slices}")
    print(f"which_slices: {which_slices}")
    print(f"feature_ex_model: {feature_ex_model}")
    print(f"classification_model: {classification_model}")
    print(f"Best trial: {study.best_trial}")
    print(f"[OPTUNA] Best trial AUC: {study.best_value:.4f}")
    print(f"[OPTUNA] Best params: {study.best_params}")


def train_classifier(
    feature_type,
    musa_feature,
    classification_model,
    feature_ex_model,
    view,
    n_slices,
    which_slices,
):
    n_trials = 40

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.BruteForceSampler()
    )
    study.optimize(
        lambda trial: objective(
            trial,
            feature_type,
            musa_feature,
            classification_model,
            feature_ex_model,
            view,
            n_slices,
            which_slices,
        ),
        n_trials=n_trials,
    )
    print_res(
        musa_feature,
        study,
        n_slices,
        which_slices,
        feature_ex_model,
        classification_model,
    )
    save_res(
        musa_feature,
        study,
        feature_type,
        view,
        n_slices,
        which_slices,
        feature_ex_model,
        classification_model,
    )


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
    parser.add_argument("--view", type=int, default=1, help="0,1,2")
    parser.add_argument("--n_slices", type=int, default=200)
    parser.add_argument(
        "--which_slices",
        type=str,
        default="middle",
        help="middle, spread_80p, spread_full",
    )
    args = parser.parse_args()

    print(f"MUSA feature: {args.musa_feature}")
    train_classifier(
        args.feature_type,
        args.musa_feature,
        args.classification_model,
        args.feature_ex_model,
        args.view,
        args.n_slices,
        args.which_slices,
    )


if __name__ == "__main__":
    main()
