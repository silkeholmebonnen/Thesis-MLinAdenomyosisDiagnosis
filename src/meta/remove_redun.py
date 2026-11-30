from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import get_data_paths


META_PATH = Path(
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "masterthesis_silke/data/meta_data.tsv"
)

OUTPUT_DIR = Path("results/duplicates")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENT_ID_COL = "record_id"
HOSPITAL_COL = "redcap_data_access_group"

sns.set_theme(style="whitegrid")


def load_split(development):
    image_ids, patient_ids, labels, _ = get_data_paths(
        development=development
    )

    assert len(image_ids) == len(labels)

    return pd.DataFrame({
        "image_id": np.asarray(image_ids).astype(str),
        "patient_id": patient_ids,
        "asymmetrical": np.asarray(labels["asymmetrical"]),
        "echogenic": np.asarray(labels["echogenic"]),
        "fan shaped": np.asarray(labels["fan shaped"]),
        "globular": np.asarray(labels["globular"]),
        "hyperechogenic": np.asarray(labels["hyperechogenic"]),
        "interupted jz": np.asarray(labels["interupted jz"]),
        "irregular jz": np.asarray(labels["irregular jz"]),
        "myometrial cysts": np.asarray(labels["myometrial cysts"]),
        "split": "Development" if development else "Test"
    })


dev = load_split(development=True)
test = load_split(development=False)

metadata = pd.read_csv(META_PATH, sep="\t")

metadata[PATIENT_ID_COL] = metadata[PATIENT_ID_COL].astype(str)
dev["patient_id"] = dev["patient_id"].astype(str)
test["patient_id"] = test["patient_id"].astype(str)

# Add hash_id_w to each split
dev = dev.merge(
    metadata[[PATIENT_ID_COL, "hash_id_w"]],
    left_on="patient_id",
    right_on=PATIENT_ID_COL,
    how="left",
    validate="many_to_one"
)

test = test.merge(
    metadata[[PATIENT_ID_COL, "hash_id_w"]],
    left_on="patient_id",
    right_on=PATIENT_ID_COL,
    how="left",
    validate="many_to_one"
)

print(f"len of dev: {len(dev)}")
print(f"len of test: {len(test)}")


# Load shared hash matches
shared_hash_path = OUTPUT_DIR / "shared_hash_ids.csv"
shared_hashes = pd.read_csv(shared_hash_path)

# Get unique test image IDs that have a match in development
image_ids_to_remove = set(
    shared_hashes["image_id_test"].astype(str).unique()
)

# Filter test set
test_clean = test[
    ~test["image_id"].isin(image_ids_to_remove)
].copy()

# Print summary
print(" --- Patients in both test and dev removal --- ")
print(f"Original test set: {len(test)} scans")
print(f"Removed scans: {len(test) - len(test_clean)}")
print(f"Cleaned test set: {len(test_clean)} scans")

# Save cleaned test image IDs
output_path = OUTPUT_DIR / "test_image_ids_clean_pat.csv"

test_clean[["image_id"]].to_csv(output_path, index=False)

print(f"Saved cleaned test IDs to: {output_path}")


# Second cleaning: Remove duplicate volumes based on hashes

hash_path = Path(
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "masterthesis_silke/results/duplicate_scans/all_volume_hashes.csv"
)

volume_hashes = pd.read_csv(
    hash_path,
    dtype={"image_id": str, "hash": str}
)

# Add volume hashes to the already cleaned test set
test_clean = test_clean.merge(
    volume_hashes[["image_id", "hash"]],
    on="image_id",
    how="left",
    validate="one_to_one"
)

# 1. Remove test scans with hashes that appear in development
dev_hashes = set(
    volume_hashes.loc[
        volume_hashes["split"] == "Development", "hash"
    ].dropna()
)

test_no_dev_duplicates = test_clean[
    ~test_clean["hash"].isin(dev_hashes)
].copy()

print(
    f"Removed due to development overlap: "
    f"{len(test_clean) - len(test_no_dev_duplicates)}"
)

# 2. Remove duplicates within the test set
test_final = test_no_dev_duplicates.drop_duplicates(
    subset="hash",
    keep="first"
).copy()

print(
    f"Removed duplicate scans within test: "
    f"{len(test_no_dev_duplicates) - len(test_final)}"
)

# 3. Final summary
print(f"\nTest set after first cleaning: {len(test_clean)}")
print(f"Final cleaned test set: {len(test_final)}")

# 4. Save final test image IDs
output_path = OUTPUT_DIR / "test_image_ids_final_clean.csv"

test_final[["image_id"]].to_csv(output_path, index=False)

print(f"Saved final cleaned test IDs to: {output_path}")


musa_features = [
    "asymmetrical",
    "echogenic",
    "fan shaped",
    "globular",
    "hyperechogenic",
    "interupted jz",
    "irregular jz",
    "myometrial cysts"
]

# Calculate prevalence in cleaned test set
prevalence = pd.DataFrame({
    "MUSA feature": musa_features,
    "Positive scans": [
        (test_final[feature] == 1).sum()
        for feature in musa_features
    ],
    "Total scans": [
        test_final[feature].notna().sum()
        for feature in musa_features
    ],
    "Prevalence (%)": [
        test_final[feature].mean() * 100
        for feature in musa_features
    ]
})

prevalence["Prevalence (%)"] = prevalence["Prevalence (%)"].round(1)

print(f"\nCleaned test set: {len(test_final)} scans")
print(prevalence.to_string(index=False))

# Save results
prevalence.to_csv(
    OUTPUT_DIR / "test_prevalence_clean.csv",
    index=False
)

dev_clean = dev.merge(
    volume_hashes[["image_id", "hash"]],
    on="image_id",
    how="left",
    validate="one_to_one"
)

# Calculate prevalence in cleaned test set
prevalence = pd.DataFrame({
    "MUSA feature": musa_features,
    "Positive scans": [
        (dev_clean[feature] == 1).sum()
        for feature in musa_features
    ],
    "Total scans": [
        dev_clean[feature].notna().sum()
        for feature in musa_features
    ],
    "Prevalence (%)": [
        dev_clean[feature].mean() * 100
        for feature in musa_features
    ]
})

prevalence["Prevalence (%)"] = prevalence["Prevalence (%)"].round(1)

print(f"\nCleaned dev set: {len(dev_clean)} scans")
print(prevalence.to_string(index=False))

# Save results
prevalence.to_csv(
    OUTPUT_DIR / "test_prevalence_clean.csv",
    index=False
)

