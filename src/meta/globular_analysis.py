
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

OUTPUT_DIR = Path("result_plots/dataset_shift/globular")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENT_ID_COL = "record_id"
HOSPITAL_COL = "redcap_data_access_group"

sns.set_theme(style="whitegrid")


def load_split(development):
    image_ids, patient_ids, labels, _ = get_data_paths(
        development=development
    )

    labels = np.asarray(labels["globular"])

    assert len(image_ids) == len(labels)

    return pd.DataFrame({
        "image_id": np.asarray(image_ids).astype(str),
        "patient_id": patient_ids,
        "globular": labels.astype(int),
        "split": "Development" if development else "Test"
    })


dev = load_split(development=True)
test = load_split(development=False)

metadata = pd.read_csv(META_PATH, sep="\t")

# Join metadata

metadata = metadata

data = pd.concat([dev, test], ignore_index=True)

metadata[PATIENT_ID_COL] = metadata[PATIENT_ID_COL].astype(str)
data["patient_id"] = data["patient_id"].astype(str)

data = data.merge(
    metadata,
    left_on="patient_id",
    right_on=PATIENT_ID_COL,
    how="left",
    validate="many_to_one"
)

print("\nMissing metadata:")
print(data[[HOSPITAL_COL]].isna().sum())

print("\nGlobular prevalence:")
print(data.groupby("split")["globular"].agg(
    ["count", "sum", "mean"]
))

print("\nGlobular prevalence:")

for split, group in data.groupby("split"):
    n_positive = (group["globular"] == 1).sum()
    n_total = len(group)
    prevalence = 100 * n_positive / n_total

    print(f"{split}: {prevalence:.1f}% ({n_positive}/{n_total} scans)")


def create_summary(df, group_col):

    # Include missing metadata as a category
    df = df.copy()
    df[group_col] = df[group_col].fillna("Unknown")

    summary = (
        df.groupby(["split", group_col])
        .agg(
            n_total=("globular", "size"),
            n_positive=("globular", "sum")
        )
        .reset_index()
    )

    # Percentage positive WITHIN each group
    summary["positive_rate"] = (
        100 * summary["n_positive"] / summary["n_total"]
    )

    # Percentage of all positive scans in each split
    positive_totals = (
        df.groupby("split")["globular"].sum()
    )

    summary["positive_distribution"] = (
        100 * summary["n_positive"] /
        summary["split"].map(positive_totals)
    )

    return summary



def plot_comparison(summary, group_col, title, filename):

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    order = sorted(summary[group_col].unique())
    palette = sns.color_palette("colorblind", 2)

    # Plot 1: Distribution among positive scans
    sns.barplot(
        data=summary,
        x=group_col,
        y="positive_distribution",
        hue="split",
        hue_order=["Development", "Test"],
        order=order,
        palette=palette,
        ax=axes[0]
    )

    axes[0].set_title("Distribution of globular-positive scans")
    axes[0].set_ylabel("% of all globular-positive scans")
    axes[0].set_xlabel(group_col)

    # Plot 2: Positive rate within group
    sns.barplot(
        data=summary,
        x=group_col,
        y="positive_rate",
        hue="split",
        hue_order=["Development", "Test"],
        order=order,
        palette=palette,
        ax=axes[1]
    )

    axes[1].set_title("Globular-positive rate within group")
    axes[1].set_ylabel("% positive within hospital")
    axes[1].set_xlabel(group_col)

    for ax in axes:
        ax.tick_params(axis="x", rotation=30)
        ax.set_ylim(bottom=0)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()


# Run analysis

for col, name in [
    (HOSPITAL_COL, "Hospital")
]:
    summary = create_summary(data, col)

    print(f"\n{name} comparison:")
    print(summary.to_string(index=False, float_format="%.1f"))

    summary.to_csv(
        OUTPUT_DIR / f"{name.lower()}_comparison.csv",
        index=False
    )

    plot_comparison(
        summary,
        group_col=col,
        title=f"Globular uterus: {name} distribution",
        filename=f"{name.lower()}_comparison.png"
    )


# --------------
numeric_cols = [
    ("merged_maternal_age_at_inclusion", "Age"),
    ("merged_maternal_bmi", "BMI"),
    ("bl_para", "Parity"),
    ("bl_number_loss_new", "Previous losses")
]

def summarize_numeric(df):
    rows = []

    for col, name in numeric_cols:
        values = pd.to_numeric(df[col], errors="coerce").dropna()

        rows.append({
            "Variable": name,
            "N": len(values),
            "Mean": values.mean(),
            "Median": values.median(),
            "Q1": values.quantile(0.25),
            "Q3": values.quantile(0.75)
        })

    return pd.DataFrame(rows)


def compare_splits(data, positive_only=False):
    if positive_only:
        data = data[data["globular"] == 1]

    print(
        "\nGLOBULAR POSITIVE SCANS"
        if positive_only else "\nALL SCANS"
    )

    summaries = []

    for split in ["Development", "Test"]:
        subset = data[
            (data["split"] == split)
        ]

        print(f"\n{split}:")
        print(f"Number of scans: {len(subset)}")
        print(f"Number of unique patients: {subset['patient_id'].nunique()}")

        summary = summarize_numeric(subset)
        summary.insert(0, "Split", split)
        summaries.append(summary)

    return pd.concat(summaries, ignore_index=True)


# Compare all scans
all_summary = compare_splits(data, positive_only=False)

# Compare globular-positive scans
positive_summary = compare_splits(data, positive_only=True)

print("\nAll scans:")
print(all_summary.round(2).to_string(index=False))

print("\nGlobular-positive scans:")
print(positive_summary.round(2).to_string(index=False))

globular_test = data[
    (data["split"] == "Test") &
    (data["globular"] == 1)
]

scans_per_patient = (
    globular_test.groupby("patient_id")
    .size()
    .reset_index(name="n_positive_scans")
    .sort_values("n_positive_scans", ascending=False)
)

print(scans_per_patient.to_string(index=False))