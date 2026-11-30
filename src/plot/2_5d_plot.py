import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns

base_path = Path(
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "masterthesis_silke/results/logistic_regression/dinov3"
)

types = ["axis", "next", "no"]
musa_features = [
    "asymmetrical",
    "echogenic",
    "fan shaped",
    "globular",
    "interupted jz",
    "irregular jz",
    "myometrial cysts"
]

# Use only independent
method = "independent"

labels = {
    "axis": "Three axes",
    "next": "Adjacent slices",
    "no": "Baseline"
}

feature_labels = {
    "asymmetrical": "Asymmetrical",
    "echogenic": "Echogenic",
    "fan shaped": "Fan-shaped",
    "globular": "Globular",
    "interupted jz": "Interrupted JZ",
    "irregular jz": "Irregular JZ",
    "myometrial cysts": "Myometrial cysts"
}

palette = sns.color_palette("colorblind", n_colors=len(types))
colors = {
    t: palette[i]
    for i, t in enumerate(types)
}

x = np.arange(len(musa_features))
width = 0.15

fig, ax = plt.subplots(figsize=(7, 5))

for i, t in enumerate(types):
    mean_aucs = []
    std_aucs = []

    for musa in musa_features:
        path = (
            base_path
            / musa
            / method
            / "view_1"
            / t
            / "validation"
            / "metrics.csv"
        )

        df = pd.read_csv(path)

        mean_aucs.append(df["Mean AUC"].iloc[0])
        std_aucs.append(df["Std AUC"].iloc[0])

    offset = (i - (len(types) - 1) / 2) * width

    ax.bar(
        x + offset,
        mean_aucs,
        width,
        yerr=std_aucs,
        capsize=0,
        color=colors[t],
        edgecolor="white",
        linewidth=0.5,
        error_kw={
            "elinewidth": 3,
            "ecolor": "#424242"
        },
        label=labels[t]
    )

ax.legend()

ax.set_xticks(x)
ax.set_xticklabels(
    [feature_labels[m] for m in musa_features],
    rotation=30,
    ha="right"
)

ax.set_ylabel("Validation AUC")
ax.set_xlabel("MUSA feature")
ax.set_title("Comparison of 2.5D approaches")

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)
ax.set_ylim(0, 1)

plt.tight_layout()

outdir = Path("result_plots/2_5D")
outdir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    outdir / "all_musa_2_5D_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()