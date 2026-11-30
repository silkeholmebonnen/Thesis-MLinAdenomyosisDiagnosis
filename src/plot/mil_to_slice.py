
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

extractors = ["dinov3", "swin"]

extractor_labels = {
    "dinov3": "DINOv3",
    "swin": "Swin"
}

extractor_hatches = {
    "dinov3": "",
    "swin": "////"
}

feature_types = ["independent", "attention_mil"]

feature_type_labels = {
    "independent": "Slice level",
    "attention_mil": "Attention-based MIL"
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
    "myometrial cysts": 100
}

palette = sns.color_palette("colorblind", n_colors=2)
colors = dict(zip(feature_types, palette))


def get_test_auc_and_std(musa, f_type, extractor):

    if f_type == "independent":

        path = (
            BASE / "results_test_cleaned"
            / "logistic_regression"
            / extractor / musa / "independent"
            / f"view_{musa_to_view[musa]}"
            / f"{musa_to_n[musa]}_middle_slices"
            / "metrics.csv"
        )

        df = pd.read_csv(path)

        return df["Mean AUC"].iloc[0], df["Std AUC"].iloc[0]

    elif f_type == "attention_mil":

        path = (
            BASE / "results_test_cleaned"
            / "attention_mil"
            / extractor / musa
            / str(musa_to_view[musa])
            / f"{musa_to_n[musa]}_middle_leave_out_None"
            / "cv_summary.csv"
        )

        df = pd.read_csv(path)

        return (
            df["mean_roc_auc"].iloc[0],
            df["std_roc_auc"].iloc[0]
        )


fig, ax = plt.subplots(figsize=(10, 5))

bar_width = 0.15
pair_gap = 0.03

x = np.arange(len(musa_features))

offsets = {
    f_type: (i - (len(feature_types) - 1) / 2)
    * (2 * bar_width + pair_gap)
    for i, f_type in enumerate(feature_types)
}

for feature_idx, musa in enumerate(musa_features):
    for f_type in feature_types:
        for j, extractor in enumerate(extractors):

            test_auc, test_std = get_test_auc_and_std(
                musa, f_type, extractor
            )

            color = colors[f_type]

            center = x[feature_idx] + offsets[f_type]

            bar_x = center + (
                j - (len(extractors) - 1) / 2
            ) * bar_width

            ax.bar(
                bar_x,
                test_auc,
                bar_width,
                yerr=test_std,
                capsize=0,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                hatch=extractor_hatches[extractor],
                error_kw={
                    "elinewidth": 3,
                    "ecolor": "#424242"
                },
                zorder=3
            )

# Axes
ax.set_xticks(x)
ax.set_xticklabels(
    [
        m.capitalize().replace("Interupted", "Interrupted")
        for m in musa_features
    ],
    rotation=35,
    ha="right"
)

ax.set_ylabel("Test AUC")
ax.set_xlabel("MUSA feature")
ax.set_ylim(0.0, 1.0)
ax.set_xlim(-0.6, len(musa_features) - 0.4)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

# Legend for classification strategies
feature_type_handles = [
    Patch(
        facecolor=colors[f_type],
        edgecolor="white",
        linewidth=0.5,
        label=feature_type_labels[f_type]
    )
    for f_type in feature_types
]

legend1 = ax.legend(
    handles=feature_type_handles,
    loc="upper left",
    frameon=False,
    ncol=2
)
ax.add_artist(legend1)

# Legend for feature extractors
extractor_handles = [
    Patch(
        facecolor="gray",
        edgecolor="white",
        linewidth=0.5,
        hatch=extractor_hatches[extractor],
        label=extractor_labels[extractor]
    )
    for extractor in extractors
]

ax.legend(
    handles=extractor_handles,
    loc="upper right",
    frameon=False,
    ncol=2
)

ax.set_title(
    "Comparison of slice-level classification and attention-based MIL"
)

plt.tight_layout()

output = Path(
    "result_plots/test/attention_mil_vs_slice_level_dinov3_swin.png"
)
output.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output, dpi=300, bbox_inches="tight")
plt.show()
