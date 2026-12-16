import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

df_merged = pd.read_csv("/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/final_compounds.csv")

sns.set_theme(style="dark", font_scale=1.1)

# Inputs

features = [
    'ln(sigma)',
    'Radius_A_site',
    'Radius_B_site',
    'Tolerance_Factor',
    'Size_Mismatch',
    'delta_nom',
    'Electronegativity_B_site',
    'Electronegativity_Difference_B_O',
    'B_site_Ionic_Potential'
]

target = 'ln(sigma)'
feature_cols = [c for c in features if c != target]

n_cubic = df_merged[df_merged['Is Hex'] == 0].shape[0]
n_hex = df_merged[df_merged['Is Hex'] == 1].shape[0]

X = df_merged[feature_cols].apply(pd.to_numeric, errors='coerce')
y = pd.to_numeric(df_merged[target], errors='coerce')

data = pd.concat([X, y.rename(target)], axis=1).dropna()
X = data[feature_cols]
y = data[target]

# Pearson correlation matrix
corr_df = X.copy()
corr_df[target] = y
pearson_corr = corr_df.corr(numeric_only=True)


# Figure layout

BG = "#171614"
DARK = "#1c1b19"
LIGHT = "#cdccca"
GRID = "#2d2c2a"
TEAL = "#01696f"
ORANGE = "#bb653b"

fig = plt.figure(figsize=(14, 6))
fig.patch.set_facecolor(LIGHT)
gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1, 1.2], hspace=0.5, wspace=1)

ax_bar = fig.add_subplot(gs[0, 0])   # spans first row
ax_corr = fig.add_subplot(gs[0, 1])  # second row, left
   # second row, right


# Top: class imbalance bar plot

ax_bar.set_facecolor(LIGHT)
for sp in ax_bar.spines.values():
    sp.set_edgecolor(GRID)

bars = ax_bar.bar(
    ["Cubic", "Hexagonal"],
    [n_cubic, n_hex],
    color=[TEAL, ORANGE],
    width=0.45,
    edgecolor="none"
)

ax_bar.set_title("Class Imbalance", color=DARK, fontsize=16, pad=12)
ax_bar.set_ylabel("Number of Compounds", color=DARK, fontsize=13)
ax_bar.tick_params(colors=DARK)
ax_bar.yaxis.grid(True, color=GRID, linewidth=0.7)
ax_bar.set_axisbelow(True)
ax_bar.set_ylim(0, max(n_cubic, n_hex) * 1.25)

for bar, val, pct in zip(bars, [n_cubic, n_hex], [f"{n_cubic/(n_cubic+n_hex)*100:.1f}%", f"{n_hex/(n_cubic+n_hex)*100:.1f}%"]):
    ax_bar.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + max(n_cubic, n_hex)*0.03,
        f"{val}\n({pct})",
        ha="center",
        va="bottom",
        color=DARK,
        fontsize=13,
        fontweight="bold"
    )

ax_bar.text(
    0.5, -0.18,
    f"{n_cubic+n_hex} total compounds | {n_cubic}:{n_hex} imbalance",
    transform=ax_bar.transAxes,
    ha="center",
    color=DARK,
    fontsize=10
)


# Bottom-left: Pearson correlation heatmap

ax_corr.set_facecolor(LIGHT)
mask = np.triu(np.ones_like(pearson_corr, dtype=bool))
cmap = sns.diverging_palette(10, 180, as_cmap=True)

sns.heatmap(
    pearson_corr,
    mask=mask,
    cmap=cmap,
    vmin=-1, vmax=1, center=0,
    square=True,
    linewidths=0.5,
    linecolor=GRID,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 8.5, "color": DARK},
    cbar_kws={"shrink": 0.8, "pad": 0.02},
    ax=ax_corr
)

ax_corr.set_title("Pearson Correlation Matrix", color=DARK, fontsize=15, pad=10)
ax_corr.tick_params(colors=DARK, length=0)
ax_corr.set_xticklabels(ax_corr.get_xticklabels(), rotation=45, ha="right", color=DARK, fontsize=9)
ax_corr.set_yticklabels(ax_corr.get_yticklabels(), rotation=0, color=DARK, fontsize=9)


# Bottom-right: Mutual information bar chart    )

plt.tight_layout()
plt.show()