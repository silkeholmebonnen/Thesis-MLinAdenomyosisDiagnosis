import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns

base_path = Path(
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "masterthesis_silke/results/logistic_regression/dinov3"
)

n_slices = [100, 200, 300, 400]

musa_features = ["asymmetrical", "echogenic", "fan shaped", "globular", "interupted jz", "irregular jz", "myometrial cysts"]
aggregation_methods = ["max", "mean", "independent"]

palette = sns.color_palette("colorblind", n_colors=len(aggregation_methods))

colors = {
    vit: palette[i]
    for i, vit in enumerate(aggregation_methods)
}

offsets = {
    "max" : 6,
    "mean": 0,
    "independent": -6
}

method_legend = {
    "max": "Volume level (max)",
    "mean": "Volume level (mean)",
    "independent": "Slice level"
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

labels = {
    "view_0": "Transversal",
    "view_1": "Sagittal",
    "view_2": "Coronal"
}


for feature in musa_features:
    plt.figure(figsize=(4, 4))
    view = musa_to_view[feature]
    view = f"view_{view}"
    for method in aggregation_methods:

        mean_aucs = []
        std_aucs = []

        for n in n_slices:
            path = (
                base_path
                / feature
                / method
                / view
                / f"{n}_middle_slices"
                / "validation"
                / "metrics.csv"
            )

            df = pd.read_csv(path)

            mean_aucs.append(df["Mean AUC"].iloc[0])
            std_aucs.append(df["Std AUC"].iloc[0])

        offset = offsets[method]
        x_positions = [n + offset for n in n_slices]

        # 1. Plot line in the background
        plt.plot(
            x_positions,
            mean_aucs,
            color=colors[method],
            linewidth=2,
            zorder=1,
            label=method_legend[method]
        )

        # 2. Plot error bars above the line
        plt.errorbar(
            x_positions,
            mean_aucs,
            yerr=std_aucs,
            fmt="none",
            ecolor=colors[method],
            capsize=0,
            elinewidth=2,
            zorder=2
        )

        # 3. Plot markers on top of everything
        plt.scatter(
            x_positions,
            mean_aucs,
            color=colors[method],
            s=20,
            zorder=3
        )

    plt.xlabel("Number of middle slices")
    plt.ylabel("Validation AUC")
    plt.title(f"Number of slices in {labels[view]} axis")
    plt.xticks(n_slices)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.ylim(0,1)

    Path("result_plots/n_slices").mkdir(exist_ok=True)
    plt.savefig(f"result_plots/n_slices/{feature}_{view}_n_slices.png", dpi=300, bbox_inches="tight")
    plt.close()