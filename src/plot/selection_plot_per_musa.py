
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

types = ["spread_80p_slices", "spread_full_slices", "middle_slices"]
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
    "spread_80p_slices": "Spread 80%",
    "spread_full_slices": "Spread full",
    "middle_slices": "Middle"
}

musa_to_view = {
    "asymmetrical": 0, 
    "echogenic": 2, 
    "fan shaped": 1, 
    "globular": 1,
    "irregular jz": 2, 
    "myometrial cysts": 1, 
    "interupted jz": 2
}

x = np.arange(len(types))
width = 0.1

musa_to_n = {
    "asymmetrical": 200, 
    "echogenic": 200, 
    "fan shaped": 200, 
    "globular": 300,
    "interupted jz": 100,
    "irregular jz": 300, 
    "myometrial cysts": 100,
}

for musa in musa_features:
    fig, ax = plt.subplots(figsize=(4, 4))

    view = musa_to_view[musa]
    view = f"view_{view}"
    for (i, method) in enumerate(aggregation_methods):

        mean_aucs = []
        std_aucs = []

        for t in types:
            path = (
                base_path
                / musa
                / method
                / view
                / f"{musa_to_n[musa]}_{t}"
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
    ax.set_xlabel("Slice selection")
    plt.title(f"Slice selection for {musa}")

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    plt.ylim(0,1)

    plt.tight_layout()
    plt.savefig(f"result_plots/selection/{musa}_{musa_to_n[musa]}_selection.png", dpi=300, bbox_inches="tight")
    plt.close()
