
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
types = ["hospital_herlev", "hospital_hillerd", "hospital_hvidovre"]
musa_features = ["fan shaped", "globular", "echogenic"]
# musa_features = ["asymmetrical", "echogenic", "fan shaped", "globular", "irregular jz", "myometrial cysts", "interupted jz"]


palette = sns.color_palette("colorblind", n_colors=len(musa_features))
colors = {
    vit: palette[i]
    for i, vit in enumerate(musa_features)
}

hatches = {
    "max": "xx",
    "mean": "",
    "independent": "//"
}

method_legend = {
    "max": "Volume level (max)",
    "mean": "Volume level (mean)",
    "independent": "Slice level"
}

labels = {
    "hospital_herlev": "Herlev",
    "hospital_hillerd": "Hillerød",
    "hospital_hvidovre": "Hvidovre"
}

musa_to_view = {
    "asymmetrical": 0, 
    "echogenic": 2, 
    "fan shaped": 1, 
    "globular": 1,
    "interupted jz": 2,
    "irregular jz": 2, 
    "myometrial cysts": 1
}

musa_to_n = {
    "asymmetrical": 200, 
    "echogenic": 200, 
    "fan shaped": 200, 
    "globular": 300,
    "interupted jz": 100,
    "irregular jz": 300, 
    "myometrial cysts": 100,
}

musa_to_class = {
    "asymmetrical": "max", 
    "echogenic": "independent", 
    "fan shaped": "independent", 
    "globular": "mean",
    "interupted jz": "mean",
    "irregular jz": "independent", 
    "myometrial cysts": "independent", 
}


x = np.arange(len(types) + 1)
width = 0.15

fig, ax = plt.subplots(figsize=(4, 4))

for i, musa in enumerate(musa_features):
    mean_aucs = []
    std_aucs = []

    for t in types:
        path = (
            base_path
            / musa
            / musa_to_class[musa]
            / f"view_{musa_to_view[musa]}"
            / t
            / f"{musa_to_n[musa]}_middle_slices"
            / "validation"
            / "metrics.csv"
        )

        df = pd.read_csv(path)

        mean_aucs.append(df["Mean AUC"].iloc[0])
        std_aucs.append(df["Std AUC"].iloc[0])

    path = (
        base_path
        / musa
        / musa_to_class[musa]
        / f"view_{musa_to_view[musa]}"
        / f"{musa_to_n[musa]}_middle_slices"
        / "validation"
        / "metrics.csv"
    )

    df = pd.read_csv(path)

    mean_aucs.append(df["Mean AUC"].iloc[0])
    std_aucs.append(df["Std AUC"].iloc[0])

    offset = (i - (len(musa_features) - 1) / 2) * width

    ax.bar(
        x + offset,
        mean_aucs,
        width,
        yerr=std_aucs,
        capsize=0,
        color=colors[musa],
        edgecolor="white",
        linewidth=0.5,
        error_kw={"elinewidth": 3, "ecolor": "#424242"},
    )

legend_elements = [
    Patch(
        facecolor=colors[musa],
        edgecolor="white",
        label=f"{musa}"
    )
    for musa in musa_features
]

ax.legend(handles=legend_elements, loc=3)

tick_labels = [labels[t] for t in types]
tick_labels.append("All")

print(tick_labels)

ax.set_xticks(x)
ax.set_xticklabels(tick_labels)
ax.set_ylabel("Validation AUC")
ax.set_xlabel("Hospital")
plt.title(f"Performance per hospital")

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)
plt.ylim(0,1)

plt.tight_layout()
plt.savefig(f"result_plots/hospitals/globular_fan_shaped.png", dpi=300, bbox_inches="tight")
plt.close()
