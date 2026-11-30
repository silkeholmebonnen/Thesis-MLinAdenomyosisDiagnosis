
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerErrorbar
from matplotlib.container import ErrorbarContainer

models = ["3D ResNet", "MIL", "Frozen ViT"]

musa_features = [
    "asymmetrical",
    "echogenic",
    "globular",
    "fan shaped",
    "interupted jz",
    "irregular jz",
    "myometrial cysts"
]

palette = sns.color_palette("colorblind", n_colors=3)
colors = dict(zip(models, palette))

# Horizontal offsets for models within each feature
offsets = {
    "3D ResNet": -0.15,
    "MIL": 0,
    "Frozen ViT": 0.15
}

fig, ax = plt.subplots(figsize=(10, 6))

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


def get_test_auc_and_std(musa, model):
    if model == "Frozen ViT":
        path = f"/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/masterthesis_silke/results_test_cleaned/logistic_regression/{musa_to_extractor[musa]}/{musa}/{musa_to_class[musa]}/view_{musa_to_view[musa]}/{musa_to_n[musa]}_middle_slices/metrics.csv"
        df = pd.read_csv(path)
        return df["Mean AUC"].iloc[0], df["Std AUC"].iloc[0]
    elif model == "MIL":
        path = f"/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/masterthesis_silke/results_test_cleaned/attention_mil/{musa_to_extractor[musa]}/{musa}/{musa_to_view[musa]}/{musa_to_n[musa]}_middle_leave_out_None/cv_summary.csv"
        df = pd.read_csv(path)
        return df["mean_roc_auc"].iloc[0], df["std_roc_auc"].iloc[0]
    elif model == "3D ResNet":
        path = f"/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/masterthesis_silke/results_test_cleaned/resnet/{musa}/cv_summary.csv"
        df = pd.read_csv(path)
        return df["mean_roc_auc"].iloc[0], df["std_roc_auc"].iloc[0]
    
def get_val_auc_and_std(musa, model):
    if model == "Frozen ViT":
        path = f"/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/masterthesis_silke/results/logistic_regression/{musa_to_extractor[musa]}/{musa}/{musa_to_class[musa]}/view_{musa_to_view[musa]}/{musa_to_n[musa]}_middle_slices/validation/metrics.csv"
        alt_path = f"/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/masterthesis_silke/results/logistic_regression/{musa_to_extractor[musa]}/{musa}/{musa_to_class[musa]}/view_{musa_to_view[musa]}/hospital_all/{musa_to_n[musa]}_middle_slices/validation/metrics.csv"
        try:
            df = pd.read_csv(path)
        except:
            df = pd.read_csv(alt_path)
        return df["Mean AUC"].iloc[0], df["Std AUC"].iloc[0]
    elif model == "MIL":
        path = f"/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/masterthesis_silke/results/attention_mil/{musa_to_extractor[musa]}/{musa}/{musa_to_view[musa]}/{musa_to_n[musa]}_middle/hidden_dim_16/cv_summary.csv"
        df = pd.read_csv(path)
        return df["mean_roc_auc"].iloc[0], df["std_roc_auc"].iloc[0]
    elif model == "3D ResNet":
        path = f"/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/masterthesis_silke/results/resnet_3d/{musa}/resnet_18/lr_1e-4/cv_summary.csv"
        df = pd.read_csv(path)
        return df["mean_roc_auc"].iloc[0], df["std_roc_auc"].iloc[0]

for feature_idx, musa in enumerate(musa_features):
    for model in models:

        x = feature_idx + offsets[model]
        color = colors[model]

        val_auc, val_std = get_val_auc_and_std(musa, model)
        test_auc, test_std = get_test_auc_and_std(musa, model)

        # Thick line between validation and test
        ax.plot(
            [x, x],
            [val_auc, test_auc],
            color=color,
            linewidth=6,
            alpha=0.3,
            solid_capstyle="round",
            zorder=2
        )

        # Validation: filled circle and thin error bar
        val_error = ax.errorbar(
            x, val_auc,
            yerr=val_std,
            fmt="o",
            color=color,
            ecolor=color,
            markerfacecolor=color,
            markeredgecolor=color,
            markersize=7,
            elinewidth=1.5,
            capsize=5,
            capthick=1.5,
            zorder=4,
            label="Validation"
        )

        # Test: empty circle and thin error bar
        test_error = ax.errorbar(
            x, test_auc,
            yerr=test_std,
            fmt="o",
            color=color,
            ecolor=color,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.5,
            markersize=7,
            elinewidth=1.5,
            capsize=5,
            capthick=1,
            zorder=5,
            label="Test"
        )

        for barlinecol in val_error[2]:
            barlinecol.set_linestyle(":")


# Axes
ax.set_xticks(range(len(musa_features)))
ax.set_xticklabels(
    [m.capitalize() for m in musa_features],
    rotation=35,
    ha="right"
)

ax.set_ylabel("AUC")
ax.set_ylim(0.0, 1.0)
ax.set_xlim(-0.55, len(musa_features) - 0.45)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

# Legend for model colors
model_handles = [
    Line2D(
        [0], [0],
        color=colors[m],
        linewidth=4,
        label=m
    )
    for m in models
]

# Legend for marker types
marker_handles = [val_error, test_error]

legend1 = ax.legend(
    handles=model_handles,
    loc="upper left",
    frameon=False,
    ncol=3
)

ax.add_artist(legend1)

ax.legend(
    handles=marker_handles,
    loc="upper right",
    frameon=False,
    ncol=2,
    bbox_to_anchor=(1, 0.97),
    handler_map={
        ErrorbarContainer: HandlerErrorbar(
            xerr_size=0,
            yerr_size=1.2
        )
    }
)

plt.tight_layout()
plt.savefig(
    "result_plots/test/validation_vs_test_auc_dup2.png",
    bbox_inches="tight"
)
plt.show()
