# ============================================================
#  GPR — OXIDE ION CONDUCTIVITY PREDICTION
#  Best Kernel Selection (5-CV inner) + LOOCV Evaluation | cubic perovskites
# ============================================================

import pandas as pd
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (RBF, Matern, RationalQuadratic,
                                               WhiteKernel, ConstantKernel as C)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ── 1. Load & Prepare Data ────────────────────────────────────
df_raw = pd.read_csv('/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/final_compounds.csv')
cub_df = df_raw[df_raw['Is Hex'] != 1].copy().reset_index(drop=True)

FEATURES = [
    'Radius_B_site',
    'Tolerance_Factor',
    'delta_nom',
    'B_site_Ionic_Potential',
    'Size_Mismatch',
    'Electronegativity_B_site',
    'Electronegativity_Difference_B_O',
    'Radius_A_site'
]

TARGET = 'ln(sigma)'
print(f"\nTotal dataset     : {len(df_raw)} compounds")
print(f"Cubic subset      : {len(cub_df)} compounds")
print(f"Features used     : {len(FEATURES)}")
print(f"Target variable   : {TARGET}")

X = cub_df[FEATURES].values
y = cub_df[TARGET].values
compounds = cub_df['Compound Name'].values
n = len(y)

# ── 2. Kernel Candidates ──────────────────────────────────────
def make_kernels():
    """Fresh kernel instances every call — avoids fitted-state leakage."""
    return {
        'RBF'               : C(1.0) * RBF(1.0)                        + WhiteKernel(1.0),
        'Matern (nu=1.5)'   : C(1.0) * Matern(1.0, nu=1.5)             + WhiteKernel(1.0),
        'Matern (nu=2.5)'   : C(1.0) * Matern(1.0, nu=2.5)             + WhiteKernel(1.0),
        'RationalQuadratic' : C(1.0) * RationalQuadratic(1.0, alpha=1.0) + WhiteKernel(1.0),
    }

# ── 3. Nested LOOCV (outer) × 5-CV (inner) ───────────────────
#
#  Outer loop : Leave-One-Out  — each sample is the test set once.
#  Inner loop : 5-fold CV on the remaining (n-1) training samples
#               used solely to pick the best kernel for that fold.
#  No information crosses the outer boundary:
#    • Scaler fitted on train_idx only, applied to test_idx.
#    • Kernel selection uses only train_idx data.
#    • Final GPR fitted on train_idx, predicts on test_idx.

loo       = LeaveOneOut()
inner_cv  = KFold(n_splits=5, shuffle=True, random_state=0)

y_pred_cv  = np.zeros(n)
y_std_cv   = np.zeros(n)
fold_kernel = []

print("\n── Nested LOOCV (outer) × 5-CV (inner) ─────────────────")

for i, (train_idx, test_idx) in enumerate(loo.split(X)):

    X_train_raw, X_test_raw = X[train_idx], X[test_idx]
    y_train,     y_test     = y[train_idx], y[test_idx]

    # Scale on train only — zero leakage
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test  = scaler.transform(X_test_raw)

    # ── Inner loop: kernel selection on this fold's training data ──
    inner_scores = {}
    for name, kernel in make_kernels().items():
        gpr = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=3,
            normalize_y=True, random_state=42
        )
        scores = []
        for inner_train, inner_val in inner_cv.split(X_train):
            gpr.fit(X_train[inner_train], y_train[inner_train])
            scores.append(r2_score(y_train[inner_val],
                                   gpr.predict(X_train[inner_val])))
        inner_scores[name] = np.mean(scores)

    best_name = max(inner_scores, key=inner_scores.get)
    fold_kernel.append(best_name)

    # ── Outer: fit on full training split, predict the left-out point ──
    model = GaussianProcessRegressor(
        kernel=make_kernels()[best_name],
        n_restarts_optimizer=10,
        normalize_y=True,
        random_state=42
    )
    model.fit(X_train, y_train)
    pred, std = model.predict(X_test, return_std=True)

    y_pred_cv[test_idx] = pred
    y_std_cv[test_idx]  = std

    if (i + 1) % 10 == 0 or i == 0:
        print(f"  Sample {i+1:>3}/{n} | Kernel: {best_name:<22} | "
              f"left-out: {compounds[test_idx[0]]}")

print(f"\nKernel usage across LOOCV folds:")
from collections import Counter
for k, v in Counter(fold_kernel).items():
    print(f"  {k:<25}: {v} folds")

# ── 4. Baseline: Mean Predictor ───────────────────────────────
y_mean_pred   = np.full_like(y, y.mean())
baseline_rmse = np.sqrt(mean_squared_error(y, y_mean_pred))
baseline_mae  = mean_absolute_error(y, y_mean_pred)
baseline_r2   = r2_score(y, y_mean_pred)

print("\n── Baseline (Mean Predictor) ─────────────────────────────")
print(f"  R²   : {baseline_r2:.4f}")
print(f"  RMSE : {baseline_rmse:.4f}")
print(f"  MAE  : {baseline_mae:.4f}")

# ── 5. GPR LOOCV Metrics ──────────────────────────────────────
sigma_actual = np.exp(y)
sigma_pred   = np.exp(np.clip(y_pred_cv, -20, 20))
residuals    = y - y_pred_cv
abs_res      = np.abs(residuals)

r2   = r2_score(y, y_pred_cv)
rmse = np.sqrt(mean_squared_error(y, y_pred_cv))
mae  = mean_absolute_error(y, y_pred_cv)
rae  = mae / baseline_mae

print("\n── GPR LOOCV Results ─────────────────────────────────────")
print(f"  R²           : {r2:.4f}")
print(f"  RMSE         : {rmse:.4f}  ({100*(baseline_rmse-rmse)/baseline_rmse:.1f}% better than baseline)")
print(f"  MAE          : {mae:.4f}  ({100*(baseline_mae-mae)/baseline_mae:.1f}% better than baseline)")
print(f"  RAE          : {rae:.4f}")
print(f"  Max |Res|    : {np.max(abs_res):.4f}")
print(f"  Median |Res| : {np.median(abs_res):.4f}")

# ── 6. Save Predictions ───────────────────────────────────────
pred_df = pd.DataFrame({
    'Compound'                   : compounds,
    'ln_sigma_Actual'            : np.round(y, 4),
    'sigma_Actual (S/cm)'        : sigma_actual,
    'ln_sigma_GPR_Predicted'     : np.round(y_pred_cv, 4),
    'sigma_GPR_Predicted (S/cm)' : sigma_pred,
    'GPR_Uncertainty (std)'      : np.round(y_std_cv, 4),
    'Residual (ln scale)'        : np.round(residuals, 4),
    'Abs_Residual'               : np.round(abs_res, 4),
    'Prediction_Quality'         : ['Good' if r < 1.0 else
                                    ('Moderate' if r < 2.0 else 'Poor')
                                    for r in abs_res]
}).sort_values('Compound').reset_index(drop=True)

pred_df.to_csv('GPR_oxide_conductivity_predictions.csv', index=False)
print("\nSaved: GPR_oxide_conductivity_predictions.csv")


# ── 7. Evaluation Plots ───────────────────────────────────────
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from collections import Counter

fig = plt.figure(figsize=(16, 11))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.38)

palette = {
    'scatter'  : '#2563EB',
    'residual' : '#DC2626',
    'bar_good' : '#16A34A',
    'bar_mid'  : '#D97706',
    'bar_poor' : '#DC2626',
}

# ── Plot 1: Predicted vs Actual (ln scale) — STRENGTH ─────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(y, y_pred_cv, color=palette['scatter'], alpha=0.78,
            edgecolors='white', linewidths=0.5, s=75)
lims = [min(y.min(), y_pred_cv.min()) - 0.5,
        max(y.max(), y_pred_cv.max()) + 0.5]
ax1.plot(lims, lims, 'k--', linewidth=1.2, label='Perfect fit')
ax1.set_xlabel('Actual ln(σ)', fontsize=11)
ax1.set_ylabel('Predicted ln(σ)', fontsize=11)
ax1.set_title(f'Predicted vs Actual\nR² = {r2:.3f}  |  RMSE = {rmse:.3f}',
              fontsize=11, fontweight='bold')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

# ── Plot 2: Predicted vs Actual (σ, log scale) — STRENGTH ─────
ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(sigma_actual, sigma_pred, color=palette['scatter'], alpha=0.78,
            edgecolors='white', linewidths=0.5, s=75)
lims_s = [min(sigma_actual.min(), sigma_pred.min()) * 0.4,
          max(sigma_actual.max(), sigma_pred.max()) * 2.5]
ax2.plot(lims_s, lims_s, 'k--', linewidth=1.2, label='Perfect fit')
ax2.set_xscale('log'); ax2.set_yscale('log')
ax2.set_xlabel('Actual σ (S/cm)', fontsize=11)
ax2.set_ylabel('Predicted σ (S/cm)', fontsize=11)
ax2.set_title('Predicted vs Actual\n(physical scale, S/cm)',
              fontsize=11, fontweight='bold')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3, which='both')

# ── Plot 3: GPR Uncertainty vs |Residual| — STRENGTH ──────────
# A well-calibrated GPR has higher std where it is more wrong.
ax3 = fig.add_subplot(gs[0, 2])
ax3.scatter(y_std_cv, abs_res, color='#7C3AED', alpha=0.75,
            edgecolors='white', linewidths=0.5, s=75)
z  = np.polyfit(y_std_cv, abs_res, 1)
xr = np.linspace(y_std_cv.min(), y_std_cv.max(), 100)
ax3.plot(xr, np.polyval(z, xr), 'r--', linewidth=1.2, label='Trend')
ax3.set_xlabel('GPR Predictive Std (ln scale)', fontsize=11)
ax3.set_ylabel('|Residual| (ln scale)', fontsize=11)
ax3.set_title('Uncertainty Calibration\n(std vs |residual|)',
              fontsize=11, fontweight='bold')
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)

# ── Plot 4: Model vs Baseline — STRENGTH ──────────────────────
ax4 = fig.add_subplot(gs[1, 0])
metrics       = ['R²', 'RMSE', 'MAE']
model_vals    = [r2,          rmse,          mae]
baseline_vals = [baseline_r2, baseline_rmse, baseline_mae]
x_pos = np.arange(len(metrics))
width = 0.35
b1 = ax4.bar(x_pos - width/2, model_vals,    width,
             label='GPR LOOCV', color=palette['scatter'], edgecolor='white')
b2 = ax4.bar(x_pos + width/2, baseline_vals, width,
             label='Baseline',  color='#9CA3AF',           edgecolor='white')
ax4.set_xticks(x_pos)
ax4.set_xticklabels(metrics, fontsize=11)
ax4.set_title('Model vs Baseline\n(Mean Predictor)', fontsize=11, fontweight='bold')
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3, axis='y')
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
             f'{h:.2f}', ha='center', va='bottom', fontsize=8)

# ── Plot 5: Residuals vs Predicted — WEAKNESS ─────────────────
ax5 = fig.add_subplot(gs[1, 1])
ax5.scatter(y_pred_cv, residuals, color=palette['residual'], alpha=0.72,
            edgecolors='white', linewidths=0.5, s=75)
ax5.axhline(0,     color='black', linewidth=1.2, linestyle='--')
ax5.axhline( rmse, color='gray',  linewidth=0.8, linestyle=':',
             label=f'±RMSE ({rmse:.2f})')
ax5.axhline(-rmse, color='gray',  linewidth=0.8, linestyle=':')
ax5.set_xlabel('Predicted ln(σ)', fontsize=11)
ax5.set_ylabel('Residual', fontsize=11)
ax5.set_title('Residuals vs Predicted\n(heteroscedasticity check)',
              fontsize=11, fontweight='bold')
ax5.legend(fontsize=9)
ax5.grid(True, alpha=0.3)

# ── Plot 6: Top Outlier Compounds — WEAKNESS ──────────────────
ax6 = fig.add_subplot(gs[1, 2])
top_n      = min(12, n)
sorted_idx = np.argsort(abs_res)[::-1]
bar_cols   = [palette['bar_poor'] if r >= 2.0 else
              (palette['bar_mid'] if r >= 1.0 else palette['bar_good'])
              for r in abs_res[sorted_idx[:top_n]]]
ax6.barh(range(top_n), abs_res[sorted_idx[:top_n]],
         color=bar_cols, edgecolor='white', linewidth=0.5)
ax6.set_yticks(range(top_n))
ax6.set_yticklabels([compounds[i][:14] for i in sorted_idx[:top_n]], fontsize=8)
ax6.axvline(1.0, color='orange', linestyle='--', linewidth=1.0, label='Moderate (1.0)')
ax6.axvline(2.0, color='red',    linestyle='--', linewidth=1.0, label='Poor (2.0)')
ax6.set_xlabel('|Residual| (ln scale)', fontsize=11)
ax6.set_title('Worst-Predicted Compounds\n(model limitations)',
              fontsize=11, fontweight='bold')
ax6.legend(fontsize=8)
ax6.grid(True, alpha=0.3, axis='x')

fig.suptitle(
    'GPR — Oxide Ion Conductivity  |  Nested LOOCV Evaluation Dashboard',
    fontsize=13, fontweight='bold', y=1.02
)

plt.savefig('GPR_evaluation_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: GPR_evaluation_dashboard_0.png")