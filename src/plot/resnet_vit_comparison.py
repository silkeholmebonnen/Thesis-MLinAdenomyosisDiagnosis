from pathlib import Path
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path(
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "masterthesis_silke"
)

models = ["3D ResNet", "Frozen ViT"]

musa_features = [
    "asymmetrical",
    "echogenic",
    "globular",
    "fan shaped",
    "interupted jz",
    "irregular jz",
    "myometrial cysts"
]

musa_to_extractor = {
    "asymmetrical": "swin",
    "echogenic": "dinov3",
    "fan shaped": "swin",
    "globular": "dinov3",
    "interupted jz": "swin",
    "irregular jz": "dinov3",
    "myometrial cysts": "swin"
}

musa_to_class = {
    "asymmetrical": "independent",
    "echogenic": "max",
    "fan shaped": "independent",
    "globular": "max",
    "interupted jz": "mean",
    "irregular jz": "mean",
    "myometrial cysts": "max"
}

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
colors = dict(zip(models, palette))


def get_test_auc_and_std(musa, model):

    if model == "Frozen ViT":

        path = (
            BASE / "results_test_cleaned"
            / "logistic_regression"
            / musa_to_extractor[musa]
            / musa
            / musa_to_class[musa]
            / f"view_{musa_to_view[musa]}"
            / f"{musa_to_n[musa]}_middle_slices"
            / "metrics.csv"
        )

        df = pd.read_csv(path)

        return df["Mean AUC"].iloc[0], df["Std AUC"].iloc[0]

    elif model == "3D ResNet":

        path = (
            BASE / "results_test_cleaned"
            / "resnet" / musa / "cv_summary.csv"
        )

        df = pd.read_csv(path)

        return (
            df["mean_roc_auc"].iloc[0],
            df["std_roc_auc"].iloc[0]
        )


fig, ax = plt.subplots(figsize=(5, 5))

bar_width = 0.25
x = np.arange(len(musa_features))

for feature_idx, musa in enumerate(musa_features):
    for i, model in enumerate(models):

        test_auc, test_std = get_test_auc_and_std(musa, model)

        offset = (i - (len(models) - 1) / 2) * bar_width

        ax.bar(
            x[feature_idx] + offset,
            test_auc,
            bar_width,
            yerr=test_std,
            capsize=0,
            color=colors[model],
            edgecolor="white",
            linewidth=0.5,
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
        m.capitalize()
        .replace("Interupted", "Interrupted")
        .replace("jz", "JZ")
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

# Legend
model_handles = [
    Patch(
        facecolor=colors[model],
        edgecolor="white",
        linewidth=0.5,
        label=model
    )
    for model in models
]

ax.legend(
    handles=model_handles,
    loc="upper left",
    frameon=False,
    ncol=2
)

ax.set_title("Comparison of 3D ResNet and frozen ViT")

plt.tight_layout()

output = Path(
    "result_plots/test/resnet_vs_best_vit_test_bars.png"
)
output.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output, dpi=300, bbox_inches="tight")
plt.show()