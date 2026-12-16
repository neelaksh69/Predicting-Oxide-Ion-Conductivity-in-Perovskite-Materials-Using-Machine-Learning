# ============================================================
#  CORAL + GPR — OXIDE ION CONDUCTIVITY PREDICTION
#  Domain Adaptation: Cubic (source) → Hexagonal (target)
#  Nested LOOCV | Ledoit-Wolf CORAL | ARD Matern 2.5 Kernel
# ============================================================

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── 1. CORAL with Ledoit-Wolf shrinkage ───────────────────────
def coral_transform(Xs, Xt):
    """
    Align source (Xs) covariance to target (Xt) covariance.
    Ledoit-Wolf shrinkage for reliable estimation at small n.
    """
    cov_s = LedoitWolf().fit(Xs).covariance_ + np.eye(Xs.shape[1])
    cov_t = LedoitWolf().fit(Xt).covariance_ + np.eye(Xt.shape[1])

    U_s, S_s, _ = np.linalg.svd(cov_s)
    cov_s_inv_sqrt = U_s @ np.diag(1.0 / np.sqrt(S_s)) @ U_s.T

    U_t, S_t, _ = np.linalg.svd(cov_t)
    cov_t_sqrt = U_t @ np.diag(np.sqrt(S_t)) @ U_t.T

    Xs_centered = Xs - np.mean(Xs, axis=0)
    return Xs_centered @ cov_s_inv_sqrt @ cov_t_sqrt

# ── 2. Structural family indicator feature ────────────────────
def add_family_feature(X, compounds):
    """Binary feature: 1.0 = Ba7 family, 0.0 = Ba3 or cubic."""
    family = np.array([1.0 if 'Ba7' in str(c) else 0.0
                       for c in compounds])
    return np.column_stack([X, family])

# ── 3. Ba3 duplication for implicit upweighting ───────────────
def augment_hex_training(X_hex_scaled, y_hex, compounds):
    """
    GPR has no sample_weight parameter.
    Duplicate Ba3 samples to implicitly upweight them —
    Ba3 compounds are harder to predict and sit at the
    edge of the cubic source distribution.
    """
    ba3_mask = np.array(['Ba3' in str(c) for c in compounds])
    X_aug = np.vstack([X_hex_scaled, X_hex_scaled[ba3_mask]])
    y_aug = np.concatenate([y_hex, y_hex[ba3_mask]])
    return X_aug, y_aug

# ── 4. Fresh kernel per fold ──────────────────────────────────
def make_kernel(n_features):
    """
    ARD Matern 2.5: one length scale per feature.
    Matern 2.5 preferred over RBF for materials data —
    assumes twice-differentiable functions, handles the
    mix of smooth and noisy feature relationships.
    WhiteKernel captures observation noise explicitly.
    """
    return (
        C(1.0, (1e-3, 1e3))
        * Matern(length_scale=np.ones(n_features),
                 length_scale_bounds=(1e-2, 1e2),
                 nu=2.5)
        + WhiteKernel(noise_level=1.0,
                      noise_level_bounds=(1e-3, 10.0))
    )

# ── 5. Load & prepare data ────────────────────────────────────
df = pd.read_csv('/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/final_compounds.csv')

TARGET   = 'ln(sigma)'
FEATURES = [
    'Radius_B_site', 'Tolerance_Factor', 'delta_nom',
    'B_site_Ionic_Potential', 'Size_Mismatch',
    'Electronegativity_B_site', 'Electronegativity_Difference_B_O',
    'Radius_A_site'
]
EXCLUDE_HEX = ['Ba3VWO8.5(hexagonal)', 'Ba3Nb0.9V0.1O8.5(hexagonal)', 'Ba3Ti0.4W1.6O8.5(hexagonal)']

cubic_df = df[df['Is Hex'] == 0].reset_index(drop=True)
hex_df   = (df[df['Is Hex'] == 1]
            .loc[~df['Compound Name'].isin(EXCLUDE_HEX)]
            .reset_index(drop=True))

print(f"Cubic source compounds : {len(cubic_df)}")
print(f"Hex target compounds   : {len(hex_df)}")
print(f"Excluded (V-site)      : {EXCLUDE_HEX}\n")

X_cubic       = cubic_df[FEATURES].values
y_cubic       = cubic_df[TARGET].values
compounds_cubic = cubic_df['Compound Name'].values

X_hex         = hex_df[FEATURES].values
y_hex         = hex_df[TARGET].values
compounds_hex = hex_df['Compound Name'].values
n_hex         = len(y_hex)

# ── 6. LOOCV ──────────────────────────────────────────────────
loo = LeaveOneOut()

predictions   = []
actuals       = []
uncertainties = []
learned_noise = []   # WhiteKernel noise per fold — diagnostic

print("Running CORAL + GPR LOOCV...\n")

for i, (train_idx, test_idx) in enumerate(loo.split(X_hex)):

    X_ht, y_ht = X_hex[train_idx], y_hex[train_idx]
    X_hx, y_hx = X_hex[test_idx],  y_hex[test_idx]
    cmp_train   = compounds_hex[train_idx]
    cmp_test    = compounds_hex[test_idx]

    # ── Impute on cubic only ──────────────────────────────────
    imputer = SimpleImputer(strategy='median')
    imputer.fit(X_cubic)
    X_cubic_imp = imputer.transform(X_cubic)
    X_ht_imp    = imputer.transform(X_ht)
    X_hx_imp    = imputer.transform(X_hx)

    # ── Scale on cubic only ───────────────────────────────────
    scaler = StandardScaler()
    scaler.fit(X_cubic_imp)
    X_cubic_sc = scaler.transform(X_cubic_imp)
    X_ht_sc    = scaler.transform(X_ht_imp)
    X_hx_sc    = scaler.transform(X_hx_imp)

    # ── CORAL: align cubic → hex_train covariance ─────────────
    X_cubic_aligned = coral_transform(X_cubic_sc, X_ht_sc)

    # ── Add structural family indicator ───────────────────────
    X_cubic_aligned = add_family_feature(X_cubic_aligned, compounds_cubic)
    X_ht_sc         = add_family_feature(X_ht_sc,         cmp_train)
    X_hx_sc         = add_family_feature(X_hx_sc,         cmp_test)

    n_features = X_cubic_aligned.shape[1]   # 8 + 1 family = 9

    # ── Ba3 augmentation for implicit upweighting ─────────────
    X_ht_aug, y_ht_aug = augment_hex_training(X_ht_sc, y_ht, cmp_train)

    # ── Combine aligned cubic + augmented hex training ────────
    X_train = np.vstack([X_cubic_aligned, X_ht_aug])
    y_train = np.concatenate([y_cubic, y_ht_aug])

    # ── Fit GPR ───────────────────────────────────────────────
    gpr = GaussianProcessRegressor(
        kernel=make_kernel(n_features),
        n_restarts_optimizer=15,
        normalize_y=True,       # essential for small datasets
        random_state=42
    )
    gpr.fit(X_train, y_train)

    # ── Predict left-out hex sample ───────────────────────────
    pred, std = gpr.predict(X_hx_sc, return_std=True)

    predictions.append(pred[0])
    actuals.append(y_hx[0])
    uncertainties.append(std[0])

    # Extract learned WhiteKernel noise for diagnostics
    try:
        noise = gpr.kernel_.k2.noise_level
    except AttributeError:
        noise = np.nan
    learned_noise.append(noise)

    print(f"  [{i+1:>2}/{n_hex}] {str(cmp_test[0]):<45} "
          f"actual={y_hx[0]:.3f}  pred={pred[0]:.3f}  "
          f"|res|={abs(y_hx[0]-pred[0]):.3f}  "
          f"std={std[0]:.3f}  noise={noise:.3f}")

# ── 7. Metrics ────────────────────────────────────────────────
actuals       = np.array(actuals)
predictions   = np.array(predictions)
uncertainties = np.array(uncertainties)
residuals     = actuals - predictions
abs_res       = np.abs(residuals)

r2   = r2_score(actuals, predictions)
rmse = np.sqrt(mean_squared_error(actuals, predictions))
mae  = mean_absolute_error(actuals, predictions)
rae  = mae / mean_absolute_error(actuals, np.full_like(actuals, actuals.mean()))

sigma_actual = np.exp(actuals)
sigma_pred   = np.exp(np.clip(predictions, -20, 20))

y_mean_pred   = np.full_like(actuals, actuals.mean())
baseline_rmse = np.sqrt(mean_squared_error(actuals, y_mean_pred))
baseline_mae  = mean_absolute_error(actuals, y_mean_pred)
baseline_r2   = r2_score(actuals, y_mean_pred)

print(f"\n── Baseline (Mean Predictor) ──────────────────────────")
print(f"  R²   : {baseline_r2:.4f}")
print(f"  RMSE : {baseline_rmse:.4f}")
print(f"  MAE  : {baseline_mae:.4f}")

print(f"\n── CORAL + GPR  LOOCV (Hexagonal) ─────────────────────")
print(f"  R²              : {r2:.4f}")
print(f"  RMSE            : {rmse:.4f}  "
      f"({100*(baseline_rmse-rmse)/baseline_rmse:.1f}% better than baseline)")
print(f"  MAE             : {mae:.4f}  "
      f"({100*(baseline_mae-mae)/baseline_mae:.1f}% better than baseline)")
print(f"  RAE             : {rae:.4f}")
print(f"  Max  |Residual| : {np.max(abs_res):.4f}")
print(f"  Median|Residual|: {np.median(abs_res):.4f}")
print(f"  Mean GPR noise  : {np.nanmean(learned_noise):.4f} "
      f"(±{np.nanstd(learned_noise):.4f})")

# ── 8. Save predictions ───────────────────────────────────────
results_df = pd.DataFrame({
    'Compound'              : compounds_hex,
    'Family'                : ['Ba7' if 'Ba7' in str(c) else 'Ba3'
                               for c in compounds_hex],
    'ln_sigma_Actual'       : np.round(actuals, 4),
    'sigma_Actual (S/cm)'   : np.round(sigma_actual, 6),
    'ln_sigma_Predicted'    : np.round(predictions, 4),
    'sigma_Predicted (S/cm)': np.round(sigma_pred, 6),
    'GPR_Uncertainty (std)' : np.round(uncertainties, 4),
    'Residual (ln scale)'   : np.round(residuals, 4),
    'Abs_Residual'          : np.round(abs_res, 4),
    'Prediction_Quality'    : ['Good' if r < 0.5 else
                               ('Moderate' if r < 1.0 else 'Poor')
                               for r in abs_res]
}).sort_values('Compound').reset_index(drop=True)

results_df.to_csv('CORAL_GPR_hex_predictions.csv', index=False)
print("\nSaved: CORAL_GPR_hex_predictions.csv")

# ── 9. Evaluation plots ───────────────────────────────────────
fig = plt.figure(figsize=(16, 11))
gsfig = gridspec.GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.40)

family_colors = np.array(['#7C3AED' if 'Ba7' in str(c) else '#F59E0B'
                           for c in compounds_hex])
palette = {'bar_good': '#16A34A', 'bar_mid': '#D97706', 'bar_poor': '#DC2626'}

# ── Plot 1: Predicted vs Actual (ln scale) ────────────────────
ax1 = fig.add_subplot(gsfig[0, 0])
for color, label in [('#7C3AED', 'Ba7 family'), ('#F59E0B', 'Ba3 family')]:
    mask = family_colors == color
    ax1.scatter(actuals[mask], predictions[mask], color=color,
                alpha=0.85, edgecolors='white', linewidths=0.5,
                s=90, label=label)
lims = [min(actuals.min(), predictions.min()) - 0.3,
        max(actuals.max(), predictions.max()) + 0.3]
ax1.plot(lims, lims, 'k--', linewidth=1.2, label='Perfect fit')
ax1.set_xlabel('Actual ln(σ)', fontsize=11)
ax1.set_ylabel('Predicted ln(σ)', fontsize=11)
ax1.set_title(f'Predicted vs Actual\nR² = {r2:.3f}  |  RMSE = {rmse:.3f}',
              fontsize=11, fontweight='bold')
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)

# ── Plot 2: Predicted vs Actual (σ, log scale) ────────────────
ax2 = fig.add_subplot(gsfig[0, 1])
for color, label in [('#7C3AED', 'Ba7 family'), ('#F59E0B', 'Ba3 family')]:
    mask = family_colors == color
    ax2.scatter(sigma_actual[mask], sigma_pred[mask], color=color,
                alpha=0.85, edgecolors='white', linewidths=0.5,
                s=90, label=label)
lims_s = [min(sigma_actual.min(), sigma_pred.min()) * 0.5,
          max(sigma_actual.max(), sigma_pred.max()) * 2.0]
ax2.plot(lims_s, lims_s, 'k--', linewidth=1.2)
ax2.set_xscale('log'); ax2.set_yscale('log')
ax2.set_xlabel('Actual σ (S/cm)', fontsize=11)
ax2.set_ylabel('Predicted σ (S/cm)', fontsize=11)
ax2.set_title('Predicted vs Actual\n(physical scale, S/cm)',
              fontsize=11, fontweight='bold')
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3, which='both')

# ── Plot 3: Uncertainty calibration ──────────────────────────
ax3 = fig.add_subplot(gsfig[0, 2])
ax3.scatter(uncertainties, abs_res, c=family_colors,
            alpha=0.85, edgecolors='white', linewidths=0.5, s=90)
z  = np.polyfit(uncertainties, abs_res, 1)
xr = np.linspace(uncertainties.min(), uncertainties.max(), 100)
ax3.plot(xr, np.polyval(z, xr), 'r--', linewidth=1.2, label='Trend')
ax3.set_xlabel('GPR Predictive Std (ln scale)', fontsize=11)
ax3.set_ylabel('|Residual| (ln scale)', fontsize=11)
ax3.set_title('Uncertainty Calibration\n(std vs |residual|)',
              fontsize=11, fontweight='bold')
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)

# ── Plot 4: Model vs Baseline ─────────────────────────────────
ax4 = fig.add_subplot(gsfig[1, 0])
metrics_list  = ['R²', 'RMSE', 'MAE']
model_vals    = [r2,          rmse,          mae]
baseline_vals = [baseline_r2, baseline_rmse, baseline_mae]
x_pos = np.arange(3); width = 0.35
b1 = ax4.bar(x_pos - width/2, model_vals,    width,
             label='CORAL+GPR', color='#2563EB', edgecolor='white')
b2 = ax4.bar(x_pos + width/2, baseline_vals, width,
             label='Baseline',  color='#9CA3AF', edgecolor='white')
ax4.set_xticks(x_pos)
ax4.set_xticklabels(metrics_list, fontsize=11)
ax4.set_title('Model vs Baseline\n(Mean Predictor)',
              fontsize=11, fontweight='bold')
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3, axis='y')
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width() / 2, h + 0.003,
             f'{h:.3f}', ha='center', va='bottom', fontsize=8)

# ── Plot 5: Residual distribution by family — WEAKNESS ────────
ax5 = fig.add_subplot(gsfig[1, 1])
ba7_res = residuals[family_colors == '#7C3AED']
ba3_res = residuals[family_colors == '#F59E0B']
vp = ax5.violinplot([ba7_res, ba3_res], positions=[1, 2],
                    showmedians=True, showextrema=True)
for body, color in zip(vp['bodies'], ['#7C3AED', '#F59E0B']):
    body.set_facecolor(color); body.set_alpha(0.6)
for part in ['cmedians', 'cbars', 'cmaxes', 'cmins']:
    vp[part].set_color('black' if part == 'cmedians' else 'gray')
ax5.axhline(0,     color='black', linewidth=1.2, linestyle='--')
ax5.axhline( rmse, color='gray',  linewidth=0.8, linestyle=':',
             label=f'±RMSE ({rmse:.2f})')
ax5.axhline(-rmse, color='gray',  linewidth=0.8, linestyle=':')
ax5.set_xticks([1, 2])
ax5.set_xticklabels(['Ba7 family', 'Ba3 family'], fontsize=11)
ax5.set_ylabel('Residual (ln scale)', fontsize=11)
ax5.set_title('Residual Distribution by Family\n(model limitations)',
              fontsize=11, fontweight='bold')
ax5.legend(fontsize=9)
ax5.grid(True, alpha=0.3, axis='y')

# ── Plot 6: Per-compound absolute residual ────────────────────
ax6 = fig.add_subplot(gsfig[1, 2])
sorted_idx = np.argsort(abs_res)[::-1]
bar_cols   = [palette['bar_poor'] if r >= 1.0 else
              (palette['bar_mid'] if r >= 0.5 else palette['bar_good'])
              for r in abs_res[sorted_idx]]
short_names = [str(compounds_hex[j]).replace('(hexagonal)', '').strip()[:18]
               for j in sorted_idx]
ax6.barh(range(n_hex), abs_res[sorted_idx],
         color=bar_cols, edgecolor='white', linewidth=0.5)
ax6.set_yticks(range(n_hex))
ax6.set_yticklabels(short_names, fontsize=7.5)
ax6.axvline(0.5, color='orange', linestyle='--',
            linewidth=1.0, label='Moderate (0.5)')
ax6.axvline(1.0, color='red',    linestyle='--',
            linewidth=1.0, label='Poor (1.0)')
ax6.set_xlabel('|Residual| (ln scale)', fontsize=11)
ax6.set_title('Per-compound Absolute Residual\n(all hex compounds)',
              fontsize=11, fontweight='bold')
ax6.legend(fontsize=8)
ax6.grid(True, alpha=0.3, axis='x')

fig.suptitle(
    'CORAL + GPR — Hexagonal Perovskites  |  LOOCV Evaluation Dashboard',
    fontsize=13, fontweight='bold', y=1.02
)
plt.savefig('CORAL_GPR_evaluation_dashboard_0.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: CORAL_GPR_evaluation_dashboard_0.png")