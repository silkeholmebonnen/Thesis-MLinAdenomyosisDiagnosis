import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns

base_path = Path(
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "masterthesis_silke/results/logistic_regression/dinov3"
)

output_dir = Path("result_plots/bubble_heatmaps")
output_dir.mkdir(parents=True, exist_ok=True)

n_slices = [100, 200, 300, 400]

types = [
    "middle_slices",
    "spread_80p_slices",
    "spread_full_slices"
]

musa_features = [
    "asymmetrical", "echogenic", "fan shaped",
    "globular", "irregular jz",
    "myometrial cysts", "interupted jz"
]

aggregation_methods = ["max", "mean", "independent"]

musa_to_view = {
    "asymmetrical": 0,
    "echogenic": 2,
    "fan shaped": 1,
    "globular": 1,
    "irregular jz": 2,
    "myometrial cysts": 1,
    "interupted jz": 2
}

type_labels = {
    "middle_slices": "Middle",
    "spread_80p_slices": "Spread 80%",
    "spread_full_slices": "Spread full"
}

method_labels = {
    "max": "Volume level (max)",
    "mean": "Volume level (mean)",
    "independent": "Slice level"
}

cmap = sns.color_palette("viridis", as_cmap=True)
size_min, size_max = 80, 700

def std_to_size(std, std_min, std_max):
    if std_max == std_min:
        return np.full_like(np.array(std, dtype=float), (size_min + size_max) / 2)

    normalized = 1 - np.clip((np.array(std) - std_min) / (std_max - std_min), 0, 1)
    return size_min + normalized * (size_max - size_min)

for musa in musa_features:
    view = f"view_{musa_to_view[musa]}"

    all_rows = []

    for method in aggregation_methods:
        for n in n_slices:
            for selection in types:
                path = (
                    base_path
                    / musa
                    / method
                    / view
                    / f"{n}_{selection}"
                    / "validation"
                    / "metrics.csv"
                )

                if not path.exists():
                    print(f"Missing: {path}")
                    continue

                df = pd.read_csv(path)

                all_rows.append({
                    "method": method,
                    "n_slices": n,
                    "selection": selection,
                    "mean_auc": df["Mean AUC"].iloc[0],
                    "std_auc": df["Std AUC"].iloc[0]
                })

    if not all_rows:
        continue

    all_results = pd.DataFrame(all_rows)

    # Feature-specific shared scales
    auc_min = max(0, all_results["mean_auc"].min() - 0.01)
    auc_max = min(1, all_results["mean_auc"].max() + 0.01)

    std_min = all_results["std_auc"].min()
    std_max = all_results["std_auc"].max()

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)

    for ax, method in zip(axes, aggregation_methods):
        results = all_results[all_results["method"] == method].copy()
        results["y"] = results["selection"].map(
            {t: i for i, t in enumerate(types)}
        )

        scatter = ax.scatter(
            results["n_slices"],
            results["y"],
            c=results["mean_auc"],
            s=std_to_size(results["std_auc"], std_min, std_max),
            cmap=cmap,
            vmin=auc_min,
            vmax=auc_max,
            edgecolors="white",
            linewidths=1
        )

        ax.set_xticks(n_slices)
        ax.set_yticks(range(len(types)))
        ax.set_yticklabels([type_labels[t] for t in types])
        ax.set_xlim(50, 450)
        ax.set_ylim(-0.5, len(types) - 0.5)

        ax.set_title(method_labels[method])
        ax.set_xlabel("Number of slices")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Slice selection")

    fig.suptitle(musa.title(), y=1.02)

    cbar = fig.colorbar(scatter, ax=axes, pad=0.02)
    cbar.set_label("Mean validation AUC")

    legend_stds = np.linspace(std_min, std_max, 3)
    handles = [
        axes[-1].scatter(
            [], [],
            s=std_to_size(std, std_min, std_max),
            color="gray",
            alpha=0.6,
            edgecolors="white",
            label=f"{std:.3f}"
        )
        for std in legend_stds
    ]

    axes[-1].legend(
        handles=handles,
        title="Std AUC",
        loc="upper left",
        bbox_to_anchor=(1.15, 1),
        frameon=False
    )

    plt.tight_layout()
    plt.savefig(
        output_dir / f"{musa}_bubble_subplots.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()