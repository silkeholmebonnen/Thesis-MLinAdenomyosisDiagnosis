
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import Patch

base_path = Path(
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "masterthesis_silke/results/logistic_regression/dinov3"
)

types = ["300_spread_80p_slices", "300_spread_full_slices", "300_middle_slices"]
musa_features = ["globular", "irregular jz"]
aggregation_methods = ["mean", "independent"]

colors = {
    "globular": "darkorange",
    "irregular jz": "forestgreen"
}

hatches = {
    "mean": "",
    "independent": "//"
}

labels = {
    "300_spread_80p_slices": "Spread 80%",
    "300_spread_full_slices": "Spread full",
    "300_middle_slices": "Middle"
}

fig, ax = plt.subplots(figsize=(4, 4))

x = np.arange(len(types))
width = 0.1

combinations = [
    (feature, method)
    for feature in musa_features
    for method in aggregation_methods
]

for i, (feature, method) in enumerate(combinations):

    mean_aucs = []
    std_aucs = []

    for t in types:
        path = (
            base_path
            / feature
            / method
            / "view_1"
            / t
            / "validation"
            / "metrics.csv"
        )

        df = pd.read_csv(path)

        mean_aucs.append(df["Mean AUC"].iloc[0])
        std_aucs.append(df["Std AUC"].iloc[0])

    offset = (i - (len(combinations) - 1) / 2) * width

    ax.bar(
        x + offset,
        mean_aucs,
        width,
        yerr=std_aucs,
        capsize=0,
        color=colors[feature],
        hatch=hatches[method],
        edgecolor="white",
        linewidth=0.5,
        error_kw={"elinewidth": 3, "ecolor": "#424242"}
    )

# Legend with all four combinations
legend_elements = [
    Patch(
        facecolor=colors[feature],
        edgecolor="white",
        hatch=hatches[method],
        label=f"{feature.capitalize()} – {method.capitalize()}"
    )
    for feature, method in combinations
]

ax.legend(handles=legend_elements, loc=3)

ax.set_xticks(x)
ax.set_xticklabels([labels[t] for t in types])
ax.set_ylabel("Validation AUC")
ax.set_xlabel("Slice selection")
plt.title("Slice selection of 300 slices")

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)
plt.ylim(0,1)

plt.tight_layout()
plt.savefig("plots/selection_300_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
