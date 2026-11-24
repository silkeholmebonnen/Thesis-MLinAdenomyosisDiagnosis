from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score
import joblib

from src.utils import get_data_n_slices
import numpy as np
import argparse

def store_posteriers(out_dir, test_posteriers, labels, image_ids, i):
    test_pos_and_labels = {}
    test_pos_and_labels.update({"image_ids": image_ids})
    test_pos_and_labels.update({"true": labels}) 
    test_pos_and_labels.update({"predicted prob": test_posteriers}) 
    outdir = Path(f"{out_dir}/{i}/posterier")
    outdir.mkdir(parents=True, exist_ok=True)
    test_df = pd.DataFrame(test_pos_and_labels)
    test_df.to_csv(f"{outdir}/fold{i}.csv")


def store_dev_metrics(out_dir, test_auc_per_fold):

    val_outdir = Path(f"{out_dir}")
    val_outdir.mkdir(parents=True, exist_ok=True)
    val = {"Mean AUC": [np.mean(test_auc_per_fold)], "Std AUC": [np.std(test_auc_per_fold)]}
    val_df = pd.DataFrame(val)
    val_df.to_csv(f"{val_outdir}/metrics.csv")

def store_meta_data(out_dir, feature_ex_model, classification_model, feature_type, view, musa):

    outdir = Path(out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(f"{outdir}/meta_data.txt", "w") as f:
        f.write(f"Feature extraction model: {feature_ex_model}\n")
        f.write(f"Classification model: {classification_model}\n")
        f.write(f"Feature type: {feature_type}\n")
        f.write(f"View: {view}\n")
        f.write(f"MUSA: {musa}\n")


def exclude_patient(features, labels, patient_ids, image_ids, exclude_id):
    mask = np.asarray(patient_ids).astype(str) != str(exclude_id)

    features = features[mask]
    labels = labels.iloc[mask].reset_index(drop=True)
    patient_ids = np.asarray(patient_ids)[mask]
    image_ids = np.asarray(image_ids)[mask]

    return features, labels, patient_ids, image_ids


def run_test_set(feature_ex_model, classification_model, musa_feature, feature_type, n, view, which_slices, leave_out_patient_id):

    feature_path = f"/dcai/projects/cu_0014/data/copl/ultrasound_ml/preextracted_features/{feature_ex_model}_view{view}_features_all.npz"
    base_model_filename = f'/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/masterthesis_silke/results/{classification_model}/{feature_ex_model}/{musa_feature}/{feature_type}/view_{view}/hospital_all/{n}_{which_slices}_slices_with_hyper_tuning'
    features, labels, patient_ids, image_ids = get_data_n_slices(feature_path, n, which=which_slices, development=False)

    print(f"Number of scans: {len(image_ids)}")
    print(f"Number of unique patients: {len(np.unique(patient_ids))}")

    if leave_out_patient_id != None:
        features, labels, patient_ids, image_ids = exclude_patient(features, labels, patient_ids, image_ids, leave_out_patient_id)
        print(f"Number of scans: {len(image_ids)}")
        print(f"Number of unique patients: {len(np.unique(patient_ids))}")

    if feature_type == "mean":
        features = features.mean(axis=1)
    elif feature_type == "max":
        features = features.max(axis=1)
    else:
        entries = features.shape[0]
        features = np.reshape(features, (entries*n, 768))
        patient_ids = np.repeat(patient_ids, n)
        image_ids = np.repeat(image_ids, n)
        labels = labels.iloc[np.repeat(np.arange(len(labels)), n)]

    labels = labels[musa_feature].to_numpy()

    print(f"Feature extraction model: {feature_ex_model}")
    print(f"Classification model: {classification_model}")
    print(f"Feature type: {feature_type}")
    print(f"View: {view}")
    print(f"Feature path: {feature_path}")
    print(f"Number of slices: {n}")


    out_dir = f"results_test_cleaned/{classification_model}/{feature_ex_model}/{musa_feature}/{feature_type}/view_{view}/{n}_{which_slices}_slices"
    if leave_out_patient_id != None:
        out_dir = f"results_test_cleaned/{classification_model}/{feature_ex_model}/{musa_feature}/{feature_type}/view_{view}/{n}_{which_slices}_slices_leave_out{leave_out_patient_id}"

    store_meta_data(out_dir, feature_ex_model, classification_model, feature_type, view, musa_feature)
    auc_per_fold = []

    for i in range(0, 5):

        
        model_filename = f"{base_model_filename}/{i}/model.joblib"
        loaded_model_joblib = joblib.load(model_filename)

        test_posteriers = loaded_model_joblib.predict_proba(features)[:,1]

        store_posteriers(out_dir, test_posteriers, labels, image_ids, i)

        if feature_type == "independent":
            agg_test_posteriers = test_posteriers.reshape(-1, n).mean(axis=1)
            agg_labels = labels.reshape(-1, n).mean(axis=1)
        else:
            agg_labels = labels
            agg_test_posteriers = test_posteriers

        auc_per_fold.append(roc_auc_score(agg_labels, agg_test_posteriers))
    
    store_dev_metrics(out_dir, auc_per_fold)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--feature_ex_model', type=str, required=True,
                        help='Model name to extract features from (usf-mae,dinov3)')
    parser.add_argument('--musa_feature', type=str, required=True,
                        help='Musa feature to predict, or all, or selected')
    parser.add_argument('--classification_model', type=str, required=True,
                        help='random_forest, logistic_regression')
    parser.add_argument('--leave_out_patient_id', type=str, default=None)
    args = parser.parse_args()

    musa_to_view = {
        "asymmetrical": 0, 
        "echogenic": 2, 
        "fan shaped": 1, 
        "globular": 1,
        "interupted jz": 2,
        "irregular jz": 2, 
        "myometrial cysts": 1
    }

    musa_to_n = {
        "asymmetrical": 200, 
        "echogenic": 200, 
        "fan shaped": 200, 
        "globular": 300,
        "interupted jz": 100,
        "irregular jz": 300, 
        "myometrial cysts": 100,
    }

    musa_to_class = {
        "asymmetrical": "max", 
        "echogenic": "independent", 
        "fan shaped": "independent", 
        "globular": "mean",
        "interupted jz": "mean",
        "irregular jz": "independent", 
        "myometrial cysts": "independent", 
    }

    musa = args.musa_feature

    run_test_set(args.feature_ex_model, args.classification_model, musa, musa_to_class[musa], musa_to_n[musa], musa_to_view[musa], "middle", args.leave_out_patient_id)

if __name__=="__main__":
    main()