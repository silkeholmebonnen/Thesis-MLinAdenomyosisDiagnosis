
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import Patch
import seaborn as sns

base_path = Path(
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "masterthesis_silke/results/logistic_regression/"
)

vits = ["dinov3","swin", "usf-mae", "ultrasam"] 
musa_features = ["asymmetrical", "echogenic", "fan shaped", "globular", "interupted jz", "irregular jz", "myometrial cysts"]
aggregation_methods = ["max", "mean", "independent"]

palette = sns.color_palette("colorblind", n_colors=len(vits))

colors = {
    vit: palette[i]
    for i, vit in enumerate(vits)
}


labels = {
    "dinov3": "DINOv3",
    "swin": "Swin",
    "usf-mae": "USF-MAE",
    "ultrasam": "UltraSam"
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



x = np.arange(len(musa_features))
width = 0.1

fig, ax = plt.subplots(figsize=(8, 5))
for i, vit in enumerate(vits):
    mean_aucs = []
    std_aucs = []

    for musa in musa_features:
        path = (
            base_path
            / vit
            / musa
            / musa_to_class[musa]
            / f"view_{musa_to_view[musa]}"
            / f"{musa_to_n[musa]}_middle_slices"
            / "validation"
            / "metrics.csv"
        )
        alt_path = (
            base_path
            / vit
            / musa
            / musa_to_class[musa]
            / f"view_{musa_to_view[musa]}"
            / "hospital_all"
            / f"{musa_to_n[musa]}_middle_slices"
            / "validation"
            / "metrics.csv"
        )
        try:
            df = pd.read_csv(path)
        except:
            df = pd.read_csv(alt_path)

        mean_aucs.append(df["Mean AUC"].iloc[0])
        std_aucs.append(df["Std AUC"].iloc[0])

    offset = (i - (len(vits) - 1) / 2) * width

    ax.bar(
        x + offset,
        mean_aucs,
        width,
        yerr=std_aucs,
        capsize=0,
        color=colors[vit],
        edgecolor="white",
        linewidth=0.5,
        error_kw={"elinewidth": 3, "ecolor": "#424242"}
    )

legend_elements = [
    Patch(
        facecolor=colors[vit],
        edgecolor="white",
        label=f"{labels[vit]}"
    )
    for vit in vits
]

ax.legend(handles=legend_elements)

ax.set_xticks(x)
ax.set_xticklabels([musa.capitalize() for musa in musa_features])
ax.set_ylabel("Validation AUC")
ax.set_xlabel("MUSA feature")
plt.title(f"Frozen ViT feature extractor")

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)
plt.ylim(0,1)

plt.tight_layout()
plt.savefig(f"result_plots/feature_ex/comparison.png", dpi=300, bbox_inches="tight")
plt.close()
