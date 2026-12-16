from classifier import y_true_all, y_prob_all, cm, acc, f1, auc
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import numpy as np
from sklearn.metrics import roc_curve


BG = "#171614"
DARK = "#1c1b19"
LIGHT = "#cdccca"
GRID = "#2d2c2a"
TEAL = "#01696f"
ORANGE = "#bb653b"


cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
labels  = ["Cubic", "Hexagonal"]
fpr, tpr, _ = roc_curve(y_true_all, y_prob_all)  # use your real arrays

metrics_names  = ["Accuracy", "F1-Score", "ROC AUC"]
metrics_values = [acc, f1, auc]   # replace with your computed values

fig = plt.figure(figsize=(20, 7))
fig.patch.set_facecolor(BG)
gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.4)
ax_cm  = fig.add_subplot(gs[0])
ax_met = fig.add_subplot(gs[1])


# Confusion matrix
cmap_cm   = sns.light_palette(TEAL, as_cmap=True)
annot_arr = np.array([[f"{cm_norm[i][j]:.2f}\n(n={cm[i][j]})"
                        for j in range(2)] for i in range(2)])
sns.heatmap(cm_norm, annot=annot_arr, fmt="", cmap=cmap_cm,
            xticklabels=labels, yticklabels=labels,
            vmin=0, vmax=1, linewidths=1.5, linecolor=GRID,
            annot_kws={"size": 13, "weight": "bold", "color": DARK},
            cbar_kws={"shrink": 0.7}, ax=ax_cm)
ax_cm.set_xlabel("Predicted",  color=LIGHT, fontsize=12)
ax_cm.set_ylabel("Actual",     color=LIGHT, fontsize=12)
ax_cm.set_title("Confusion Matrix (LOOCV)\nNormalised", color=LIGHT, fontsize=13)
ax_cm.set_xticklabels(labels, color=LIGHT, fontsize=11)
ax_cm.set_yticklabels(labels, color=LIGHT, fontsize=11, rotation=0)
ax_cm.tick_params(length=0)

# Metrics
ax_met.set_facecolor(DARK)
for sp in ax_met.spines.values(): sp.set_edgecolor(GRID)
bars2 = ax_met.barh(np.arange(3), metrics_values, height=0.5,
                    color=TEAL, edgecolor="none", zorder=3)
ax_met.set_yticks(np.arange(3))
ax_met.set_yticklabels(metrics_names, color=LIGHT, fontsize=13)
ax_met.set_xlim(0.88, 1.005)
ax_met.set_xlabel("Score", color=LIGHT, fontsize=12)
ax_met.set_title("LOOCV Metrics\nRandom Forest Classifier", color=LIGHT, fontsize=13)
ax_met.tick_params(colors=LIGHT)
ax_met.xaxis.grid(True, color=GRID, linewidth=0.7, zorder=0)
ax_met.set_axisbelow(True)
for bar, val in zip(bars2, metrics_values):
    ax_met.text(0.889, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", ha="left",
                color="white", fontsize=13, fontweight="bold", zorder=4)

# ROC Curve
plt.style.use("dark_background")

fpr, tpr, _ = roc_curve(y_true_all, y_prob_all)

fig, ax = plt.subplots(figsize=(7, 6))
fig.patch.set_facecolor("#171614")
ax.set_facecolor("#1c1b19")

ax.plot(fpr, tpr, color="#01696f", linewidth=2.5,
        label=f"RF Classifier (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], linestyle="--", color="#7a7974",
        linewidth=1.5, label="Random Classifier")
ax.fill_between(fpr, tpr, alpha=0.08, color="#01696f")

ax.set_xlabel("False Positive Rate", color="#cdccca")
ax.set_ylabel("True Positive Rate", color="#cdccca")
ax.set_title("ROC Curve (LOOCV)", color="#cdccca")
ax.tick_params(colors="#cdccca")
for spine in ax.spines.values():
    spine.set_edgecolor("#2d2c2a")

ax.legend(loc="lower right", facecolor="#1c1b19", edgecolor="#2d2c2a",
          labelcolor="#cdccca")
ax.grid(True, alpha=0.25)

plt.tight_layout()
plt.show()