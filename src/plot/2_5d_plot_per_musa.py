
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import Patch
import seaborn as sns

base_path = Path(
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "masterthesis_silke/results/logistic_regression/dinov3"
)

types = ["axis", "next", "no"]
musa_features = ["asymmetrical", "echogenic", "fan shaped", "globular", "irregular jz", "myometrial cysts", "interupted jz"]
aggregation_methods = ["max", "mean", "independent"]

palette = sns.color_palette("colorblind", n_colors=len(aggregation_methods))
colors = {
    vit: palette[i]
    for i, vit in enumerate(aggregation_methods)
}

method_legend = {
    "max": "Volume level (max)",
    "mean": "Volume level (mean)",
    "independent": "Slice level"
}

labels = {
    "axis": "Three axes",
    "next": "Adjacent slices",
    "no": "Baseline"
}


x = np.arange(len(types))
width = 0.1

for musa in musa_features:
    fig, ax = plt.subplots(figsize=(4, 4))
    for (i, method) in enumerate(aggregation_methods):

        mean_aucs = []
        std_aucs = []

        for t in types:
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

        offset = (i - (len(aggregation_methods) - 1) / 2) * width

        ax.bar(
            x + offset,
            mean_aucs,
            width,
            yerr=std_aucs,
            capsize=0,
            color=colors[method],
            edgecolor="white",
            linewidth=0.5,
            error_kw={"elinewidth": 3, "ecolor": "#424242"}
        )

    legend_elements = [
        Patch(
            facecolor=colors[method],
            edgecolor="white",
            label=f"{method_legend[method]}"
        )
        for method in aggregation_methods
    ]

    ax.legend(handles=legend_elements, loc=3)

    ax.set_xticks(x)
    ax.set_xticklabels([labels[t] for t in types])
    ax.set_ylabel("Validation AUC")
    ax.set_xlabel("2.5D approach")
    plt.title(f"2.5D approach for {musa}")

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    plt.ylim(0,1)

    plt.tight_layout()
    plt.savefig(f"result_plots/2_5D/{musa}_2_5D.png", dpi=300, bbox_inches="tight")
    plt.close()
