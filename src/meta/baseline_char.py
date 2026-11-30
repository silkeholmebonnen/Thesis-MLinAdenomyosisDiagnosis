
import pandas as pd
import numpy as np
from pathlib import Path
from src.utils import get_data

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

patient_df = merged_meta.drop_duplicates(
    subset="record_id", # hash_id_w
    keep="first"
).copy()

numeric_cols = [
    ("merged_maternal_age_at_inclusion", "Age"),
    ("merged_maternal_bmi", "BMI"),
    ("bl_para", "Parity"),
    ("bl_number_loss_new", "Previous losses")
]

rows = []

for col_name, readable in numeric_cols:
    values = pd.to_numeric(
        patient_df[col_name], errors="coerce"
    ).dropna()

    median = values.median()
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    avg = values.mean()
    min = values.min()
    max = values.max()

    rows.append({
        "Variable": readable,
        "N": len(values),
        "Median": round(median, 1),
        "Mean": round(avg, 1),
        "Min": round(min, 1),
        "Max": round(max, 1),
        "Q1": round(q1, 1),
        "Q3": round(q3, 1),
        "Median (IQR)": f"{median:.1f} ({q1:.1f}–{q3:.1f})"
    })

# Calculate days between inclusion and follow-up
incl_date = pd.to_datetime(patient_df["incl_date"], errors="coerce")
followup_date = pd.to_datetime(patient_df["date_followup"], errors="coerce")

days_between = (followup_date - incl_date).dt.days.dropna()

median = days_between.median()
q1 = days_between.quantile(0.25)
q3 = days_between.quantile(0.75)
avg = days_between.mean()
min_val = days_between.min()
max_val = days_between.max()

rows.append({
    "Variable": "Time to follow-up (days)",
    "N": len(days_between),
    "Median": round(median, 1),
    "Mean": round(avg, 1),
    "Min": round(min_val, 1),
    "Max": round(max_val, 1),
    "Q1": round(q1, 1),
    "Q3": round(q3, 1),
    "Median (IQR)": f"{median:.1f} ({q1:.1f}–{q3:.1f})"
})

df = pd.DataFrame(rows)

output_path = Path("results/meta/char_table_session.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print(df)
