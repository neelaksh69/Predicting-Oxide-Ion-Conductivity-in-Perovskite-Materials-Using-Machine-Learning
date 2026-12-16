# ============================================================
#  XGBOOST (GradientBoosting) — OXIDE ION CONDUCTIVITY
#  GridSearchCV Tuning + LOOCV | Dataset: final_compounds_with_Phex.csv
# ============================================================

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, cross_val_predict, KFold, LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import time

# ── 1. Load & Prepare Data ────────────────────────────────────
df_raw = pd.read_csv('/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/final_compounds.csv')
df = df_raw[df_raw['Is Hex'] != 1.0]  # cubic only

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


TARGET = 'ln(sigma)'
print(f"\nTotal dataset     : {len(df_raw)} compounds")
print(f"Cubic Subset  : {len(df)} compounds")
print(f"Features used     : {len(FEATURES)}")
print(f"Target variable   : {TARGET}")

X = df[FEATURES].values
Y = df[TARGET]
y = df[TARGET].values
compounds = df['Compound Name'].values
n = len(y)

cv5 = KFold(n_splits=5, shuffle=True, random_state=42)
loo = LeaveOneOut()

# ── 2. GridSearchCV — Hyperparameter Tuning ──────────────────
param_grid = {
    'n_estimators'      : [200, 400, 600],
    'learning_rate'     : [0.05, 0.1, 0.2],
    'max_depth'         : [3, 4],
    'subsample'         : [0.8, 1.0],
    'colsample_bytree'  : [0.8],
    'reg_alpha'         : [0],
    'reg_lambda'        : [1, 5],
}
n_combos = 1
for v in param_grid.values():
    n_combos *= len(v)
print(f"Inner grid size   : {n_combos} candidates")
 
inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)

CHECKPOINT_PATH = '/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Model/Cubic Perovskites/nested_loocv_checkpoint.csv'

# ── Set to True to ignore any saved progress and start from fold 1 ──
RESTART_FROM_SCRATCH = True

if RESTART_FROM_SCRATCH and os.path.exists(CHECKPOINT_PATH):
    os.remove(CHECKPOINT_PATH)
    print("Old checkpoint deleted. Starting from fold 1.")

y_pred_nested = np.full(n, np.nan)
best_params_per_fold = [None] * n
start_fold = 0

if os.path.exists(CHECKPOINT_PATH):
    ckpt = pd.read_csv(CHECKPOINT_PATH)
    ckpt['best_params'] = ckpt['best_params'].astype('object')
    done_mask = ckpt['done'].values.astype(bool)
    for idx in np.where(done_mask)[0]:
        y_pred_nested[idx] = ckpt.loc[idx, 'y_pred']
        best_params_per_fold[idx] = ckpt.loc[idx, 'best_params']
    start_fold = int(done_mask.sum())
    print(f"Resuming from checkpoint: {start_fold}/{n} folds already completed.")
else:
    init_df = pd.DataFrame({
        'row_idx': np.arange(n),
        'compound': compounds,
        'done': False,
        'y_pred': np.nan,
        'best_params': pd.Series([''] * n, dtype='object'),
    })
    init_df.to_csv(CHECKPOINT_PATH, index=False)

# ── Outer LOOCV loop ─────────────────────────────────────────
t0 = time.time()                      # <-- this was the missing line
n_to_run = n - start_fold
folds_done_this_run = 0

for i, (train_idx, test_idx) in enumerate(loo.split(X)):
    if not np.isnan(y_pred_nested[test_idx[0]]):
        continue  # already done in a prior run, skip

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    gs = GridSearchCV(
        XGBRegressor(random_state=42),
        param_grid, cv=inner_cv, scoring='r2', n_jobs=-1, verbose=0
    )
    gs.fit(X_train, y_train)

    best_model = gs.best_estimator_
    pred = best_model.predict(X_test)[0]
    y_pred_nested[test_idx[0]] = pred
    best_params_per_fold[test_idx[0]] = str(gs.best_params_)

    ckpt = pd.read_csv(CHECKPOINT_PATH)
    ckpt['best_params'] = ckpt['best_params'].astype('object')
    ckpt.loc[test_idx[0], 'done'] = True
    ckpt.loc[test_idx[0], 'y_pred'] = pred
    ckpt.loc[test_idx[0], 'best_params'] = str(gs.best_params_)
    ckpt.to_csv(CHECKPOINT_PATH, index=False)

    folds_done_this_run += 1
    if folds_done_this_run % 5 == 0 or folds_done_this_run == n_to_run:
        elapsed = time.time() - t0
        remaining = n_to_run - folds_done_this_run
        print(f"  Fold {test_idx[0]+1} ({folds_done_this_run}/{n_to_run} this run) done | "
              f"elapsed {elapsed/60:.1f} min | "
              f"est. remaining {elapsed/folds_done_this_run*remaining/60:.1f} min")

print(f"\nNested LOOCV complete in {(time.time()-t0)/60:.1f} minutes (this run)")

# Parse best_params back from string (needed if resumed from checkpoint, where they're stored as str)
import ast
best_params_per_fold = [ast.literal_eval(p) if isinstance(p, str) else p for p in best_params_per_fold]
 
# ── 4. Evaluation Metrics (leakage-free) ─────────────────────
residuals = y - y_pred_nested
abs_res = np.abs(residuals)
 
r2   = r2_score(y, y_pred_nested)
mse  = mean_squared_error(y, y_pred_nested)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y, y_pred_nested)
rae  = mae / mean_absolute_error(y, np.full_like(y, y.mean()))
 
print(f"\n{'='*55}")
print(f"  NESTED LOOCV RESULTS (no tuning leakage)")
print(f"{'='*55}")
print(f"  R²     : {r2:.4f}")
print(f"  MSE    : {mse:.4f}")
print(f"  RMSE   : {rmse:.4f}")
print(f"  MAE    : {mae:.4f}")
print(f"  RAE    : {rae:.4f}")
print(f"  Max |Res|    : {np.max(abs_res):.4f}")
print(f"  Median |Res| : {np.median(abs_res):.4f}")
 
# ── 5. Save Predictions + per-fold chosen hyperparameters ────
sigma_actual = np.exp(y)
sigma_pred = np.exp(np.clip(y_pred_nested, -20, 20))
 
pred_df = pd.DataFrame({
    'Compound'                    : compounds,
    'ln_sigma_Actual'             : np.round(y, 4),
    'sigma_Actual (S/cm)'         : sigma_actual,
    'ln_sigma_NestedLOOCV_Pred'   : np.round(y_pred_nested, 4),
    'sigma_NestedLOOCV_Pred (S/cm)': sigma_pred,
    'Residual (ln scale)'         : np.round(residuals, 4),
    'Abs_Residual'                : np.round(abs_res, 4),
    'Best_Params_ThisFold'        : best_params_per_fold,
}).sort_values('Compound').reset_index(drop=True)
 
pred_df.to_csv('/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Model/Cubic Perovskites/nested_loocv_predictions.csv', index=False)
print("\nSaved: nested_loocv_predictions.csv")
 
# Quick check: how much did the chosen hyperparameters vary across folds?
# (If they're highly consistent, your original single-fit hyperparameters
# were probably fine and leakage was minor. If they vary wildly, that's
# itself informative about how sensitive tuning is to which point is held out.)
params_df = pd.DataFrame(best_params_per_fold)
print("\nHyperparameter stability across outer folds (mode / most common value):")
for col in params_df.columns:
    print(f"  {col:20s}: mode={params_df[col].mode()[0]}, "
          f"n_unique={params_df[col].nunique()}/{len(params_df)}")


from xgboost import XGBRegressor as _XGBRegressor
 
mode_params = {col: params_df[col].mode()[0] for col in params_df.columns}
print(f"\nRefitting one model on full data with mode hyperparameters for "
      f"feature-importance plot: {mode_params}")
final_model = _XGBRegressor(random_state=42, **mode_params)
final_model.fit(X, y)
feature_names = FEATURES
importances = pd.Series(final_model.feature_importances_,
                         index=feature_names).sort_values(ascending=False)
print("\nFeature Importances (full-data refit, mode hyperparameters):")
print(importances.to_string())
 
# Baseline (mean predictor) — unchanged from before, depends only on y
y_mean_pred = np.full_like(y, y.mean())
baseline_mse  = mean_squared_error(y, y_mean_pred)
baseline_rmse = np.sqrt(baseline_mse)
baseline_mae  = mean_absolute_error(y, y_mean_pred)
baseline_r2   = r2_score(y, y_mean_pred)
 
fig = plt.figure(figsize=(16, 11))
gs_fig = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)
 
palette = {
    'scatter'  : '#2563EB',
    'residual' : '#DC2626',
    'bar_good' : '#16A34A',
    'bar_mid'  : '#D97706',
    'bar_poor' : '#DC2626',
    'hist'     : '#7C3AED',
}
 
# ── Plot 1: Predicted vs Actual (ln scale) ───────────────────
ax1 = fig.add_subplot(gs_fig[0, 0])
ax1.scatter(y, y_pred_nested, color=palette['scatter'], alpha=0.78,
            edgecolors='white', linewidths=0.5, s=75)
lims = [min(y.min(), y_pred_nested.min()) - 0.5,
        max(y.max(), y_pred_nested.max()) + 0.5]
ax1.plot(lims, lims, 'k--', linewidth=1.2, label='Perfect fit')
ax1.set_xlabel('Actual ln(σ)', fontsize=11)
ax1.set_ylabel('Predicted ln(σ)', fontsize=11)
ax1.set_title(f'Predicted vs Actual (Nested LOOCV)\nR² = {r2:.3f}  |  RMSE = {rmse:.3f}',
              fontsize=11, fontweight='bold')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)
 
# ── Plot 2: Predicted vs Actual (σ, log scale) ───────────────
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
 
# ── Plot 3: Feature Importances (full-data refit) ────────────
ax3 = fig.add_subplot(gs_fig[0, 2])
feature_symbols = {
    'Electronegativity_Difference_B_O' : r'$|\chi_B - \chi_O|$',
    'delta_nom'                        : r'$\delta_{nom}$',
    'Electronegativity_B_site'         : r'$\chi_B$',
    'B_site_Ionic_Potential'           : r'$\phi_B$',
    'Tolerance_Factor'                 : r'$t$',
    'Size_Mismatch'                    : r'$|R_A - R_B|$',
    'Radius_B_site'                    : r'$R_B$',
    'Radius_A_site'                    : 'Radius_A_site',
}
imp_vals      = importances.values
imp_names_sym = [feature_symbols.get(f, f) for f in importances.index.tolist()]
bar_colors    = ['#1D4ED8'] + ['#2563EB'] * (len(imp_names_sym) - 1)
ax3.barh(imp_names_sym[::-1], imp_vals[::-1],
         color=bar_colors[::-1], edgecolor='white', linewidth=0.5)
ax3.set_xlabel('Importance Score', fontsize=11)
ax3.set_title('Feature Importances\n(full-data refit, mode params)',
              fontsize=11, fontweight='bold')
ax3.grid(True, alpha=0.3, axis='x')
ax3.tick_params(axis='y', labelsize=12)
 
# ── Plot 4: Model vs Baseline ─────────────────────────────────
ax4 = fig.add_subplot(gs_fig[1, 0])
metrics       = ['R²', 'RMSE', 'MAE']
model_vals    = [r2,           rmse,          mae]
baseline_vals = [baseline_r2,  baseline_rmse, baseline_mae]
x_pos = np.arange(len(metrics))
width = 0.35
b1 = ax4.bar(x_pos - width/2, model_vals,    width,
             label='Nested LOOCV', color=palette['scatter'], edgecolor='white')
b2 = ax4.bar(x_pos + width/2, baseline_vals, width,
             label='Baseline',     color='#9CA3AF',          edgecolor='white')
ax4.set_xticks(x_pos)
ax4.set_xticklabels(metrics, fontsize=11)
ax4.set_title('Model vs Baseline\n(Mean Predictor)', fontsize=11, fontweight='bold')
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3, axis='y')
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
              f'{h:.2f}', ha='center', va='bottom', fontsize=8)
 
# ── Plot 5: Residuals vs Predicted ────────────────────────────
ax5 = fig.add_subplot(gs_fig[1, 1])
ax5.scatter(y_pred_nested, residuals, color=palette['residual'], alpha=0.72,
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
 
# ── Plot 6: Top Outlier Compounds ─────────────────────────────
ax6 = fig.add_subplot(gs_fig[1, 2])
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
    'XGBoost — Oxide Ion Conductivity  |  Nested LOOCV Evaluation Dashboard',
    fontsize=13, fontweight='bold', y=1.02
)

plt.savefig('/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Model/Cubic Perovskites/XGBoost_nested_evaluation_dashboard.png',
            dpi=150, bbox_inches='tight')
plt.show()
print("Saved: XGBoost_nested_evaluation_dashboard_1.png")