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

extractors = ["dinov3", "usf-mae", "ultrasam", "swin"]

extractor_labels = {
    "dinov3": "DINOv3",
    "usf-mae": "USF-MAE",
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

fig, ax = plt.subplots(figsize=(7, 5))

width = 0.15
x = np.arange(len(musa_features))


for feature_idx, musa in enumerate(musa_features):
    for i, extractor in enumerate(extractors):

        test_auc, test_std = get_val_auc_and_std(musa, extractor)

        color = colors[extractor]

        offset = (i - (len(extractors) - 1) / 2) * width

        # Test bar: solid filled bar
        ax.bar(
            x[feature_idx] + offset,
            test_auc,
            width,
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

ax.set_ylabel("Validation AUC")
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


plt.tight_layout()
plt.title("Comparison of feature extraction models")


output = Path(
    "result_plots/test/feature_extractors_independent_val_bars.png"
)
output.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output, dpi=300, bbox_inches="tight")
plt.show()