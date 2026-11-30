
import pandas as pd
import numpy as np
from pathlib import Path
from src.utils import get_data
import matplotlib.pyplot as plt

meta_data_path = (
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "masterthesis_silke/data/meta_data.tsv"
)

features_path = (
    "/dcai/projects/cu_0014/data/copl/ultrasound_ml/"
    "preextracted_features/dinov3_view1_features_v1.npz"
)

meta_data_df = pd.read_csv(meta_data_path, sep="\t")

features, labels, patient_ids, image_ids = get_data(
    "stacked", features_path, subset="all"
)

dev_data = pd.DataFrame({
    "image_id": image_ids,
    "record_id": patient_ids
})

merged_meta = dev_data.merge(
    meta_data_df,
    how="left",
    on="record_id",
    validate="many_to_one"
)

print(len(merged_meta))

outdir = Path(f"result_plots/distribution")
outdir.mkdir(parents=True, exist_ok=True)

patient_count = merged_meta["hash_id_w"].value_counts()
plt.figure()
plot = patient_count.value_counts().sort_index().plot(kind="bar")
plot.bar_label(plot.containers[0])
plt.xlabel("Number of scans per patient")
plt.ylabel("Number of patients")
plt.title("Distribution of scans per patient")
plt.savefig(f"{outdir}/patient_distribution.png")
plt.close()

session_count = merged_meta["record_id"].value_counts()
plt.figure()
plot = session_count.value_counts().sort_index().plot(kind="bar")
plot.bar_label(plot.containers[0])
plt.xlabel("Number of scans per session")
plt.ylabel("Number of sessions")
plt.title("Distribution of scans per session")
plt.savefig(f"{outdir}/session_distribution.png")
plt.close()

sessions_per_patient = (
    merged_meta.groupby("hash_id_w")["record_id"]
    .nunique()
)

plt.figure()
fig, ax = plt.subplots(figsize=(4, 4.8))
plot = sessions_per_patient.value_counts().sort_index().plot(kind="bar")
plot.bar_label(plot.containers[0])

plt.xlabel("Number of sessions per patient")
plt.ylabel("Number of patients")
plt.title("Distribution of sessions per patient")
plt.tight_layout()
plt.savefig(f"{outdir}/sessions_per_patient_distribution.png")
plt.close()