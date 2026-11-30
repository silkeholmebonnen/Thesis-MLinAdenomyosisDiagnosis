
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D

BASE = Path(
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "masterthesis_silke"
)

extractors = ["dinov3", "usf_mae", "ultrasam", "swin"]

extractor_labels = {
    "dinov3": "DINOv3",
    "usf_mae": "USF-MAE",
    "ultrasam": "UltraSAM",
    "swin": "Swin"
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
classifier = "independent"

palette = sns.color_palette("colorblind", n_colors=4)
colors = dict(zip(extractors, palette))

offsets = {
    extractor: offset
    for extractor, offset in zip(
        extractors, [-0.24, -0.08, 0.08, 0.24]
    )
}


def get_test_auc_and_std(musa, extractor):
    path = (
        BASE / "results_test_cleaned"
        / "logistic_regression"
        / extractor / musa / classifier
        / f"view_{musa_to_view[musa]}"
        / f"{musa_to_n[musa]}_middle_slices"
        / "metrics.csv"
    )

    df = pd.read_csv(path)
    return df["Mean AUC"].iloc[0], df["Std AUC"].iloc[0]


def get_val_auc_and_std(musa, extractor):
    path = (
        BASE / "results"
        / "logistic_regression"
        / extractor / musa / classifier
        / f"view_{musa_to_view[musa]}" 
        / "hospital_all"
        / f"{musa_to_n[musa]}_middle_slices_with_hyper_tuning"
        / "validation" / "metrics.csv"
    )

    df = pd.read_csv(path)
    return df["Mean AUC"].iloc[0], df["Std AUC"].iloc[0]



fig, ax = plt.subplots(figsize=(11, 6))

for feature_idx, musa in enumerate(musa_features):
    for extractor in extractors:

        val_auc, val_std = get_val_auc_and_std(
            musa, extractor
        )
        test_auc, test_std = get_test_auc_and_std(
            musa, extractor
        )

        x = feature_idx + offsets[extractor]
        color = colors[extractor]

        # Thick line between validation and test
        ax.plot(
            [x, x],
            [val_auc, test_auc],
            color=color,
            linewidth=6,
            alpha=0.3,
            solid_capstyle="round",
            zorder=2
        )

        # Validation: filled circle
        val_error = ax.errorbar(
            x, val_auc,
            yerr=val_std,
            fmt="o",
            color=color,
            ecolor=color,
            markerfacecolor=color,
            markeredgecolor=color,
            markersize=7,
            elinewidth=1.5,
            capsize=5,
            capthick=1.5,
            zorder=4
        )

        # Test: empty circle
        test_error = ax.errorbar(
            x, test_auc,
            yerr=test_std,
            fmt="o",
            color=color,
            ecolor=color,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.5,
            markersize=7,
            elinewidth=1.5,
            capsize=5,
            capthick=1,
            zorder=5
        )

        # Dotted validation error bars
        for barlinecol in val_error[2]:
            barlinecol.set_linestyle(":")


# Axes
ax.set_xticks(range(len(musa_features)))
ax.set_xticklabels(
    [m.capitalize() for m in musa_features],
    rotation=35,
    ha="right"
)

ax.set_ylabel("AUC")
ax.set_ylim(0.0, 1.0)
ax.set_xlim(-0.6, len(musa_features) - 0.4)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

plt.title("Comparison of feature extraction models")

# Legend: feature extractors
extractor_handles = [
    Line2D(
        [0], [0],
        color=colors[e],
        linewidth=4,
        label=extractor_labels[e]
    )
    for e in extractors
]

legend1 = ax.legend(
    handles=extractor_handles,
    loc="upper left",
    frameon=False,
    ncol=4
)

ax.add_artist(legend1)

# Legend: validation vs test
marker_handles = [
    Line2D(
        [0], [0],
        marker="o",
        linestyle="none",
        markerfacecolor="gray",
        markeredgecolor="gray",
        markersize=7,
        label="Validation"
    ),
    Line2D(
        [0], [0],
        marker="o",
        linestyle="none",
        markerfacecolor="white",
        markeredgecolor="gray",
        markeredgewidth=1.5,
        markersize=7,
        label="Test"
    )
]

ax.legend(
    handles=marker_handles,
    loc="upper right",
    frameon=False,
    ncol=2,
    bbox_to_anchor=(1, 0.94)
)

plt.tight_layout()

output = Path(
    "result_plots/test/"
    "feature_extractors_independent_validation_vs_test.png"
)
output.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output, dpi=300, bbox_inches="tight")
plt.show()
