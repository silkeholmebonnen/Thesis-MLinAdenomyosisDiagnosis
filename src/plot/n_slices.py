import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns

base_path = Path(
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "masterthesis_silke/results/logistic_regression/dinov3"
)

n_slices = [100, 200, 300, 400]

musa_features = [
    "asymmetrical",
    "echogenic",
    "fan shaped",
    "globular",
    "interupted jz",
    "irregular jz",
    "myometrial cysts"
]

method = "independent"

musa_to_view = {
    "asymmetrical": 1,
    "echogenic": 2,
    "fan shaped": 1,
    "globular": 1,
    "interupted jz": 2,
    "irregular jz": 2,
    "myometrial cysts": 1
}

feature_labels = {
    "asymmetrical": "Asymmetrical",
    "echogenic": "Echogenic",
    "fan shaped": "Fan-shaped",
    "globular": "Globular",
    "irregular jz": "Irregular JZ",
    "myometrial cysts": "Myometrial cysts",
    "interupted jz": "Interrupted JZ"
}

palette = sns.color_palette("colorblind", n_colors=len(n_slices))
colors = {
    n: palette[i]
    for i, n in enumerate(n_slices)
}

x = np.arange(len(musa_features))
width = 0.15

fig, ax = plt.subplots(figsize=(7, 5))

for i, n in enumerate(n_slices):
    mean_aucs = []
    std_aucs = []

    for musa in musa_features:
        view = f"view_{musa_to_view[musa]}"

        path = (
            base_path
            / musa
            / method
            / view
            / f"{n}_middle_slices"
            / "validation"
            / "metrics.csv"
        )

        df = pd.read_csv(path)

        mean_aucs.append(df["Mean AUC"].iloc[0])
        std_aucs.append(df["Std AUC"].iloc[0])

    offset = (i - (len(n_slices) - 1) / 2) * width

    ax.bar(
        x + offset,
        mean_aucs,
        width,
        yerr=std_aucs,
        capsize=0,
        color=colors[n],
        edgecolor="white",
        linewidth=0.5,
        error_kw={
            "elinewidth": 3,
            "ecolor": "#424242"
        },
        label=f"{n} slices"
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
ax.set_title("Comparison of number of middle slices")

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)
ax.set_ylim(0, 1)

plt.tight_layout()

outdir = Path("result_plots/n_slices")
outdir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    outdir / "all_musa_n_slices_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()