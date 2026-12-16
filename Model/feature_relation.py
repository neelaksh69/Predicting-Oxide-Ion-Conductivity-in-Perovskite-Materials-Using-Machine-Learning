import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/final_compounds.csv")
features_ard = [
    'Radius_B_site', 'Tolerance_Factor', 'delta_nom',
    'B_site_Ionic_Potential', 'Size_Mismatch',
    'Electronegativity_B_site', 'Electronegativity_Difference_B_O','Radius_A_site'
]


hex_df = df[df['Is Hex'] != 1].reset_index(drop=True)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.ravel()

for i, feat in enumerate(features_ard):
    axes[i].scatter(hex_df[feat], hex_df['ln(sigma)'],
                    color='steelblue', edgecolors='white', s=80)
    
    # Fit both linear and quadratic
    x = hex_df[feat].values
    y = hex_df['ln(sigma)'].values
    
    x_range = np.linspace(x.min(), x.max(), 100)
    
    # Linear fit
    lin_coef = np.polyfit(x, y, 1)
    axes[i].plot(x_range, np.polyval(lin_coef, x_range),
                 'r-', lw=1.5, label='Linear')
    
    # Quadratic fit
    quad_coef = np.polyfit(x, y, 2)
    axes[i].plot(x_range, np.polyval(quad_coef, x_range),
                 'g--', lw=1.5, label='Quadratic')
    
    axes[i].set_xlabel(feat.replace('_', ' '), fontsize=9)
    axes[i].set_ylabel('ln(σ)')
    axes[i].legend(fontsize=7)
    axes[i].grid(True, alpha=0.3)


plt.suptitle('Feature vs ln(σ) — Linear vs Quadratic Fit', fontweight='bold')
plt.tight_layout()
plt.savefig('feature_linearity_check.png', dpi=150, bbox_inches='tight')