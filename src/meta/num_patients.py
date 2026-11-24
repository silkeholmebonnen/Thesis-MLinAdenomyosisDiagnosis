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

# Exclude missing hashes to avoid matching NaN values
dev_valid = dev.dropna(subset=["hash_id_w"])
test_valid = test.dropna(subset=["hash_id_w"])

print(f"len of dev: {len(dev)}")
print(f"len of dev valid: {len(dev_valid)}")
print(f"len of test: {len(test)}")
print(f"len of test_valid: {len(test_valid)}")

# Find all matching test-development pairs
matches = test_valid.merge(
    dev_valid,
    on="hash_id_w",
    how="inner",
    suffixes=("_test", "_dev")
)

# Keep relevant columns
matches = matches[[
    "image_id_test",
    "patient_id_test",
    "hash_id_w",
    "image_id_dev",
    "patient_id_dev"
]]

matches = matches.sort_values(
    ["hash_id_w", "image_id_test", "image_id_dev"]
)

# Count unique matching test scans
n_test_matches = matches["image_id_test"].nunique()

print(f"Total test scans: {len(test)}")
print(f"Test scans with matching hash_id_w in development: {n_test_matches}")
print(f"Percentage of test scans: {100 * n_test_matches / len(test):.2f}%")
print(f"Unique shared hash_id_w values: {matches['hash_id_w'].nunique()}")
print(f"Total matching test-development pairs: {len(matches)}")

print("\nMatching rows:")
print(matches.to_string(index=False))

# Save results
matches.to_csv(OUTPUT_DIR / "shared_hash_ids.csv", index=False)