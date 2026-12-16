# ============================================================
#  SVR — OXIDE ION CONDUCTIVITY PREDICTION
#  Validation Run: NESTED LOOCV (outer) + GridSearchCV (inner)
#  No data leakage: scaling and hyperparameter selection are
#  refit inside every outer fold, using only that fold's
#  training data.
#  Dataset: final_compounds_with_Phex.csv (cubic only, Is Hex != 1)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from collections import Counter
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── 1. Load & Prepare Data ────────────────────────────────────
df_raw = pd.read_csv('/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/final_compounds.csv')
df = df_raw[df_raw['Is Hex'] != 1.0]   # cubic only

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
print(f"Cubic subset      : {len(df)} compounds")
print(f"Features used     : {len(FEATURES)}")
print(f"Target variable   : {TARGET}")

X = df[FEATURES].values
y = df[TARGET].values
compounds = df['Compound Name'].values
n = len(y)

# ── 2. Nested LOOCV Setup ─────────────────────────────────────
# Outer loop  : LeaveOneOut -> honest generalization estimate
# Inner loop  : GridSearchCV (5-fold) -> hyperparameter selection
# Scaler is refit on the outer-training fold only, every iteration.
# The held-out point never contributes to scaling or to hyperparameter choice.

param_grid = {
    'C'      : [0.1, 1, 10, 100, 500],   
    'epsilon': [0.1, 0.5, 1.0],           
    'gamma'  : ['scale', 0.01, 0.1, 1],   
    'kernel' : ['rbf', 'poly'],
    'degree' : [2, 3]
}

loo = LeaveOneOut()
y_pred_loo = np.zeros(n)
best_params_per_fold = []

print(f"\nRunning nested LOOCV ({n} outer folds, 5-fold inner grid search)...")
for fold_idx, (train_idx, test_idx) in enumerate(loo.split(X)):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Scale using TRAINING FOLD ONLY - held-out point is never seen by the scaler
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # Inner CV picks hyperparameters using only the n-1 training points
    inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)
    gs = GridSearchCV(SVR(), param_grid, cv=inner_cv,
                       scoring='r2', n_jobs=-1, verbose=0)
    gs.fit(X_train_sc, y_train)

    best_params_per_fold.append(gs.best_params_)
    y_pred_loo[fold_idx] = gs.predict(X_test_sc)[0]

    if (fold_idx + 1) % 5 == 0 or fold_idx == n - 1:
        print(f"  Fold {fold_idx + 1:>3d}/{n}  |  test = {compounds[test_idx][0]:<20s}  "
              f"|  best params = {gs.best_params_}")

# Hyperparameter stability check across outer folds
kernel_counts = Counter(p['kernel'] for p in best_params_per_fold)
print("\n── Hyperparameter stability across outer folds ────────")
print(f"  Kernel selected     : {dict(kernel_counts)}")
print(f"  C values (unique)   : {sorted(set(p['C'] for p in best_params_per_fold))}")
print(f"  epsilon (unique)    : {sorted(set(p['epsilon'] for p in best_params_per_fold))}")

# Convert from ln(sigma) -> sigma (S/cm)
sigma_actual = np.exp(y)
sigma_pred   = np.exp(np.clip(y_pred_loo, -20, 20))
residuals    = y - y_pred_loo
abs_residuals= np.abs(residuals)

# ── 3. Evaluation Metrics ────────────────────────────────────
r2   = r2_score(y, y_pred_loo)
mse  = mean_squared_error(y, y_pred_loo)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y, y_pred_loo)
rae  = mae / mean_absolute_error(y, np.full_like(y, y.mean()))

y_mean_pred = np.full_like(y, y.mean())   # predict the training mean for every sample

baseline_mse  = mean_squared_error(y, y_mean_pred)
baseline_rmse = np.sqrt(baseline_mse)
baseline_mae  = mean_absolute_error(y, y_mean_pred)
baseline_r2   = r2_score(y, y_mean_pred)  # by definition ~0, useful sanity check

print("\n── Baseline (Mean Predictor) ──────────────────────────")
print(f"  R2   : {baseline_r2:.4f}")
print(f"  MSE  : {baseline_mse:.4f}")
print(f"  RMSE : {baseline_rmse:.4f}")
print(f"  MAE  : {baseline_mae:.4f}")

print(f"\n{'='*50}")
print(f"  NESTED LOOCV RESULTS — Oxide Ion Conductivity")
print(f"{'='*50}")
print(f"  R2                   : {r2:.4f}")
print(f"  MSE                  : {mse:.4f}")
print(f"  RMSE                 : {rmse:.4f}")
print(f"  MAE                  : {mae:.4f}")
print(f"  RAE                  : {rae:.4f}")
print(f"  Max  |Residual|      : {np.max(abs_residuals):.4f}")
print(f"  Median |Residual|    : {np.median(abs_residuals):.4f}")
print(f"{'='*50}")

# ── 4. Save Predictions ──────────────────────────────────────
pred_df = pd.DataFrame({
    'Compound'                   : compounds,
    'ln_sigma_Actual'            : np.round(y, 4),
    'sigma_Actual (S/cm)'        : sigma_actual,
    'ln_sigma_SVR_Predicted'     : np.round(y_pred_loo, 4),
    'sigma_SVR_Predicted (S/cm)' : sigma_pred,
    'Residual (ln scale)'        : np.round(residuals, 4),
    'Abs_Residual'               : np.round(abs_residuals, 4),
    'Prediction_Quality'         : ['Good' if r < 1.0 else
                                    ('Moderate' if r < 2.0 else 'Poor')
                                    for r in abs_residuals]
}).sort_values('Compound').reset_index(drop=True)

pred_df.to_csv('SVR_oxide_conductivity_predictions.csv', index=False)
print("\nSaved: SVR_oxide_conductivity_predictions.csv")

# ── 5. Quality Summary ───────────────────────────────────────
for q in ['Good','Moderate','Poor']:
    cnt = (pred_df['Prediction_Quality'] == q).sum()
    print(f"  {q:8s}: {cnt} compounds ({cnt/n*100:.1f}%)")

# ── 6. Final Deployable Model ─────────────────────────────────
# This block is SEPARATE from evaluation. It fits one scaler and one
# GridSearchCV on the FULL dataset to produce a single model for making
# predictions on brand-new, unseen compounds. This is not leakage because
# its performance is NOT what's being reported above - the nested LOOCV
# score above is the honest estimate of how well this modelling PROCEDURE
# generalizes. Report the nested LOOCV metrics in the dissertation, not
# a score from this final model refit on all the data.
final_scaler = StandardScaler()
X_sc_full = final_scaler.fit_transform(X)

final_cv = KFold(n_splits=5, shuffle=True, random_state=42)
final_gs = GridSearchCV(SVR(), param_grid, cv=final_cv,
                         scoring='r2', n_jobs=-1, verbose=0)
final_gs.fit(X_sc_full, y)
best_svr = final_gs.best_estimator_

print("\n── Final Deployable Model (fit on full dataset) ────────")
print(f"  Best Params  : {final_gs.best_params_}")
print(f"  Best CV R2   : {final_gs.best_score_:.4f}  (5-fold CV on full data — "
      f"for reference only, NOT the generalization estimate)")
print("  Ready for predictions on new, unseen compounds.")

# ── 7. Evaluation Plots ────────────────────────────────────────
fig = plt.figure(figsize=(16, 11))
gs_fig = gridspec.GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.38)

palette = {
    'scatter'  : '#7C3AED',
    'residual' : '#DC2626',
    'bar_good' : '#16A34A',
    'bar_mid'  : '#D97706',
    'bar_poor' : '#DC2626',
}

# ── Plot 1: Predicted vs Actual (ln scale) — STRENGTH ─────────
ax1 = fig.add_subplot(gs_fig[0, 0])
ax1.scatter(y, y_pred_loo, color=palette['scatter'], alpha=0.78,
            edgecolors='white', linewidths=0.5, s=75)
lims = [min(y.min(), y_pred_loo.min()) - 0.5,
        max(y.max(), y_pred_loo.max()) + 0.5]
ax1.plot(lims, lims, 'k--', linewidth=1.2, label='Perfect fit')
ax1.set_xlabel('Actual ln(σ)', fontsize=11)
ax1.set_ylabel('Predicted ln(σ)', fontsize=11)
ax1.set_title(f'Predicted vs Actual\nR² = {r2:.3f}  |  RMSE = {rmse:.3f}',
              fontsize=11, fontweight='bold')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

# ── Plot 2: Predicted vs Actual (σ, log scale) — STRENGTH ─────
ax2 = fig.add_subplot(gs_fig[0, 1])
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

# ── Plot 3: Cumulative Error Distribution — STRENGTH ──────────
ax3 = fig.add_subplot(gs_fig[0, 2])
thresholds = np.linspace(0, abs_residuals.max(), 300)
cumulative  = [(abs_residuals <= t).mean() * 100 for t in thresholds]
ax3.plot(thresholds, cumulative, color=palette['scatter'], linewidth=2)
for thr, col, lbl in [(1.0, 'orange', '|res|≤1'), (2.0, 'red', '|res|≤2')]:
    pct = (abs_residuals <= thr).mean() * 100
    ax3.axvline(thr, color=col, linestyle='--', linewidth=1.0)
    ax3.axhline(pct, color=col, linestyle=':', linewidth=0.8)
    ax3.text(thr + 0.05, pct - 5, f'{pct:.0f}%', color=col, fontsize=9)
ax3.set_xlabel('|Residual| threshold (ln scale)', fontsize=11)
ax3.set_ylabel('Compounds within threshold (%)', fontsize=11)
ax3.set_title('Cumulative Error Distribution\n(higher/steeper = better)',
              fontsize=11, fontweight='bold')
ax3.set_ylim(0, 105)
ax3.grid(True, alpha=0.3)

# ── Plot 4: Model vs Baseline — STRENGTH ──────────────────────
ax4 = fig.add_subplot(gs_fig[1, 0])
metrics       = ['R²', 'RMSE', 'MAE']
model_vals    = [r2,          rmse,          mae]
baseline_vals = [baseline_r2, baseline_rmse, baseline_mae]
x_pos = np.arange(len(metrics))
width = 0.35
b1 = ax4.bar(x_pos - width/2, model_vals,    width,
             label='SVR nested LOOCV', color=palette['scatter'], edgecolor='white')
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
ax5 = fig.add_subplot(gs_fig[1, 1])
ax5.scatter(y_pred_loo, residuals, color=palette['residual'], alpha=0.72,
            edgecolors='white', linewidths=0.5, s=75)
ax5.axhline(0,     color='black', linewidth=1.2, linestyle='--')
ax5.axhline( rmse, color='gray',  linewidth=0.8, linestyle=':',
             label=f'±RMSE ({rmse:.2f})')
ax5.axhline(-rmse, color='gray',  linewidth=0.8, linestyle=':')

# Annotate the ± epsilon tube using the most common epsilon across outer folds
# (each fold can have a different best epsilon under nested LOOCV, unlike the
# single fixed model in the original leaky script, so we report the mode)
most_common_eps = Counter(p['epsilon'] for p in best_params_per_fold).most_common(1)[0][0]
ax5.axhspan(-most_common_eps, most_common_eps, alpha=0.08, color='blue',
            label=f'ε-tube (mode ε={most_common_eps:.2f})')
ax5.set_xlabel('Predicted ln(σ)', fontsize=11)
ax5.set_ylabel('Residual', fontsize=11)
ax5.set_title('Residuals vs Predicted\n(ε-tube + heteroscedasticity check)',
              fontsize=11, fontweight='bold')
ax5.legend(fontsize=9)
ax5.grid(True, alpha=0.3)

# ── Plot 6: Worst-Predicted Compounds — WEAKNESS ──────────────
ax6 = fig.add_subplot(gs_fig[1, 2])
top_n      = min(12, n)
sorted_idx = np.argsort(abs_residuals)[::-1]
bar_cols   = [palette['bar_poor'] if r >= 2.0 else
              (palette['bar_mid'] if r >= 1.0 else palette['bar_good'])
              for r in abs_residuals[sorted_idx[:top_n]]]
ax6.barh(range(top_n), abs_residuals[sorted_idx[:top_n]],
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
    'SVR — Oxide Ion Conductivity  |  Nested LOOCV Evaluation Dashboard',
    fontsize=13, fontweight='bold', y=1.02
)

#plt.savefig('SVR_evaluation_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: SVR_evaluation_dashboard.png")