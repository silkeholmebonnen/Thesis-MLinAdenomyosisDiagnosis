import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns

base_path = Path(
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "masterthesis_silke/results/resnet_3d"
)

musa_features = ["globular", "irregular jz"]
models = ["resnet_18", "resnet_50"]

labels = {
    "resnet_18": "ResNet-18",
    "resnet_50": "ResNet-50"
}

feature_labels = {
    "globular": "Globular",
    "irregular jz": "Irregular JZ"
}

palette = sns.color_palette("colorblind", n_colors=len(models))
colors = {
    model: palette[i]
    for i, model in enumerate(models)
}

x = np.arange(len(musa_features))
width = 0.1

fig, ax = plt.subplots(figsize=(4, 4))

for i, model in enumerate(models):
    mean_aucs = []
    std_aucs = []

    for musa in musa_features:
        path = (
            base_path
            / musa
            / model
            / "lr_1e-4"
            / "cv_summary.csv"
        )

        df = pd.read_csv(path)

        mean_aucs.append(df["mean_roc_auc"].iloc[0])
        std_aucs.append(df["std_roc_auc"].iloc[0])

    offset = (i - (len(models) - 1) / 2) * width

    ax.bar(
        x + offset,
        mean_aucs,
        width,
        yerr=std_aucs,
        capsize=0,
        color=colors[model],
        edgecolor="white",
        linewidth=0.5,
        error_kw={
            "elinewidth": 3,
            "ecolor": "#424242"
        },
        label=labels[model]
    )

ax.legend()

ax.set_xticks(x)
ax.set_xticklabels([feature_labels[m] for m in musa_features])

ax.set_ylabel("Validation AUC")
ax.set_xlabel("MUSA feature")
ax.set_title("Comparison of 3D ResNet models")

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)
ax.set_ylim(0, 1)

plt.tight_layout()

outdir = Path("result_plots/resnet_comparison")
outdir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    outdir / "resnet18_vs_resnet50_192_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()