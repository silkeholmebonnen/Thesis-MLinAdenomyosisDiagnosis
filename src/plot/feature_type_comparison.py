from matplotlib.patches import Patch

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path(
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "masterthesis_silke"
)

extrator = "dinov3"

feature_types = ["mean", "max", "independent"]

feature_type_labels = {
    "mean": "Volume level (mean)",
    "max": "Volume level (max)",
    "independent": "Slice level"
}

musa_features = [
    "asymmetrical",
    "echogenic",
    "globular",
    "fan shaped",
    "interupted jz",
    "irregular jz",
    "myometrial cysts"
]


musa_to_view = {
    "asymmetrical": 1, 
    "echogenic": 2, 
    "fan shaped": 1, 
    "globular": 1,
    "interupted jz": 2,
    "irregular jz": 2, 
    "myometrial cysts": 1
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

view = 1
n_slices = 100

palette = sns.color_palette("colorblind", n_colors=4)
colors = dict(zip(feature_types, palette))

offsets = {
    f_type: offset
    for f_type, offset in zip(
        feature_types, [-0.16, 0.0, 0.16]
    )
}


def get_test_auc_and_std(musa, f_type):
    path = (
        BASE / "results_test_cleaned"
        / "logistic_regression"
        / extrator / musa / f_type
        / f"view_{musa_to_view[musa]}"
        / f"{musa_to_n[musa]}_middle_slices"
        / "metrics.csv"
    )

    df = pd.read_csv(path)
    return df["Mean AUC"].iloc[0], df["Std AUC"].iloc[0]


def get_val_auc_and_std(musa, f_type):
    path = (
        BASE / "results"
        / "logistic_regression"
        / extrator / musa / f_type
        / f"view_{musa_to_view[musa]}" 
        / "hospital_all"
        / f"{musa_to_n[musa]}_middle_slices_with_hyper_tuning"
        / "validation" / "metrics.csv"
    )

    df = pd.read_csv(path)
    return df["Mean AUC"].iloc[0], df["Std AUC"].iloc[0]

fig, ax = plt.subplots(figsize=(13, 6))

bar_width = 0.08
pair_gap = 0.03

offsets = {
    extractor: (i - (len(feature_types) - 1) / 2) * (2 * bar_width + pair_gap)
    for i, extractor in enumerate(feature_types)
}

for feature_idx, musa in enumerate(musa_features):
    for f_type in feature_types:

        val_auc, val_std = get_val_auc_and_std(musa, f_type)
        test_auc, test_std = get_test_auc_and_std(musa, f_type)

        color = colors[f_type]
        center = feature_idx + offsets[f_type]

        val_x = center - bar_width / 2
        test_x = center + bar_width / 2

        # Validation bar: filled with color + white hatch lines
        ax.bar(
            val_x,
            val_auc,
            bar_width,
            yerr=val_std,
            capsize=0,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            hatch="////",
            error_kw={
                "elinewidth": 3,
                "ecolor": "#424242"
            },
            zorder=3
        )

        # Test bar: solid filled bar
        ax.bar(
            test_x,
            test_auc,
            bar_width,
            yerr=test_std,
            capsize=0,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            error_kw={
                "elinewidth": 3,
                "ecolor": "#424242"
            },
            zorder=3
        )

# Axes
ax.set_xticks(range(len(musa_features)))
ax.set_xticklabels(
    [m.capitalize() for m in musa_features],
    rotation=35,
    ha="right"
)

ax.set_ylabel("AUC")
ax.set_xlabel("MUSA feature")
ax.set_ylim(0.0, 1.0)
ax.set_xlim(-0.6, len(musa_features) - 0.4)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

# Legend for feature extractors
extractor_handles = [
    Patch(
        facecolor=colors[e],
        edgecolor="white",
        linewidth=0.5,
        label=feature_type_labels[e]
    )
    for e in feature_types
]

legend1 = ax.legend(
    handles=extractor_handles,
    loc="upper left",
    frameon=False,
    ncol=4
)
ax.add_artist(legend1)

# Legend for validation vs test
split_handles = [
    Patch(
        facecolor="gray",
        edgecolor="white",
        linewidth=0.5,
        hatch="////",
        label="Validation"
    ),
    Patch(
        facecolor="gray",
        edgecolor="white",
        linewidth=0.5,
        label="Test"
    )
]

ax.legend(
    handles=split_handles,
    loc="upper right",
    frameon=False,
    ncol=2
)

plt.title("Comparison of classification strategies")

plt.tight_layout()

output = Path(
    f"result_plots/test/feature_type_validation_vs_test_bars_{extrator}.png"
)
output.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output, dpi=300, bbox_inches="tight")
plt.show()