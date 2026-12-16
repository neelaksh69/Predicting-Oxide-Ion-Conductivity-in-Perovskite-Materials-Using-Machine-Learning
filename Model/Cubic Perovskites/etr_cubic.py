import time
import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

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
print(f"\nTotal dataset     : {len(df_raw)} compounds")
print(f"Cubic subset      : {len(df)} compounds")
print(f"Features used     : {len(FEATURES)}")
print(f"Target variable   : {TARGET}")

X = df[FEATURES].values
y = df[TARGET].values
compounds = df['Compound Name'].values
n = len(y)

param_grid = {
    'n_estimators'     : [100, 200, 300, 500],
    'max_depth'        : [None, 5, 10, 15],
    'max_features'     : ['sqrt', 'log2', 0.5, None],
    'min_samples_split': [2, 5, 10, 15],
    'min_samples_leaf' : [1, 2, 4, 6]
}

loo = LeaveOneOut()

y_pred_loo = np.zeros(n)
best_params_per_fold = []

t0 = time.time()
for fold_i, (train_idx, test_idx) in enumerate(loo.split(X)):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)

    gs = GridSearchCV(
        ExtraTreesRegressor(random_state=42),
        param_grid,
        cv=inner_cv,
        scoring='r2',
        n_jobs=-1,
        verbose=0
    )
    gs.fit(X_train, y_train)

    best_params_per_fold.append(gs.best_params_)


    y_pred_loo[fold_i] = gs.best_estimator_.predict(X_test)[0]

    if (fold_i + 1) % 10 == 0 or (fold_i + 1) == n:
        elapsed = time.time() - t0
        print(f"  fold {fold_i + 1:3d}/{n}  "
              f"({elapsed:6.1f}s elapsed)  "
              f"best_params: {gs.best_params_}")

print(f"\nNested LOOCV complete in {time.time() - t0:.1f}s")


sigma_actual = np.exp(y)
sigma_pred   = np.exp(np.clip(y_pred_loo, -20, 20))
residuals    = y - y_pred_loo
abs_res      = np.abs(residuals)

# ── 3. Evaluation Metrics ────────────────────────────────────
r2   = r2_score(y, y_pred_loo)
mse  = mean_squared_error(y, y_pred_loo)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y, y_pred_loo)
rae  = mae / mean_absolute_error(y, np.full_like(y, y.mean()))

y_mean_pred = np.full_like(y, y.mean())
baseline_mse  = mean_squared_error(y, y_mean_pred)
baseline_rmse = np.sqrt(baseline_mse)
baseline_mae  = mean_absolute_error(y, y_mean_pred)
baseline_r2   = r2_score(y, y_mean_pred)

print("\n-- Baseline (Mean Predictor) --------------------------")
print(f"  R2   : {baseline_r2:.4f}")
print(f"  MSE  : {baseline_mse:.4f}")
print(f"  RMSE : {baseline_rmse:.4f}")
print(f"  MAE  : {baseline_mae:.4f}")

print(f"\n{'='*50}")
print(f"  ET NESTED LOOCV RESULTS - Oxide Ion Conductivity")
print(f"{'='*50}")
print(f"  R2        : {r2:.4f}")
print(f"  MSE       : {mse:.4f}")
print(f"  RMSE      : {rmse:.4f}")
print(f"  MAE       : {mae:.4f}")
print(f"  RAE       : {rae:.4f}")
print(f"  Max |Res| : {np.max(abs_res):.4f}")
print(f"  Median|Res|: {np.median(abs_res):.4f}")

# ── 4. Hyperparameter stability across folds ─────────────────

params_df = pd.DataFrame(best_params_per_fold)
print("\nHyperparameter selection frequency across outer folds:")
for col in params_df.columns:
    print(f"\n{col}:")
    print(params_df[col].value_counts().to_string())

params_df.insert(0, 'Compound', compounds)
params_df.to_csv('ET_nested_loocv_best_params_per_fold.csv', index=False)
print("\nSaved: ET_nested_loocv_best_params_per_fold.csv")

# ── 5. Save Predictions ──────────────────────────────────────
pred_df = pd.DataFrame({
    'Compound'                  : compounds,
    'ln_sigma_Actual'           : np.round(y, 4),
    'sigma_Actual (S/cm)'       : sigma_actual,
    'ln_sigma_ET_Predicted'     : np.round(y_pred_loo, 4),
    'sigma_ET_Predicted (S/cm)' : sigma_pred,
    'Residual (ln scale)'       : np.round(residuals, 4),
    'Abs_Residual'              : np.round(abs_res, 4),
    'Prediction_Quality'        : ['Good' if r < 1.0 else
                                   ('Moderate' if r < 2.0 else 'Poor')
                                   for r in abs_res]
}).sort_values('Compound').reset_index(drop=True)

pred_df.to_csv('ET_oxide_conductivity_predictions_nested.csv', index=False)
print("Saved: ET_oxide_conductivity_predictions_nested.csv")

# ── 6. Feature Importances (report from a SEPARATE full-data fit) ─

final_gs = GridSearchCV(
    ExtraTreesRegressor(random_state=42),
    param_grid,
    cv=KFold(n_splits=5, shuffle=True, random_state=42),
    scoring='r2',
    n_jobs=-1
)
final_gs.fit(X, y)
best_et_full = final_gs.best_estimator_

feature_names = df[FEATURES].columns.tolist()
importances = pd.Series(best_et_full.feature_importances_,
                        index=feature_names).sort_values(ascending=False)
print("\nFeature Importances (full-data refit, for reporting only):")
print(importances.to_string())

# ── 7. Evaluation Plots ───────────────────────────────────────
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

ax1 = fig.add_subplot(gs_fig[0, 0])
ax1.scatter(y, y_pred_loo, color=palette['scatter'], alpha=0.78,
            edgecolors='white', linewidths=0.5, s=75)
lims = [min(y.min(), y_pred_loo.min()) - 0.5,
        max(y.max(), y_pred_loo.max()) + 0.5]
ax1.plot(lims, lims, 'k--', linewidth=1.2, label='Perfect fit')
ax1.set_xlabel('Actual ln(σ)', fontsize=11)
ax1.set_ylabel('Predicted ln(σ)', fontsize=11)
ax1.set_title(f'Predicted vs Actual (Nested LOOCV)\nR² = {r2:.3f}  |  RMSE = {rmse:.3f}',
              fontsize=11, fontweight='bold')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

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

ax3 = fig.add_subplot(gs_fig[0, 2])
feature_symbols = {
    'Electronegativity_Difference_B_O' : r'$|\chi_B - \chi_O|$',
    'delta_nom'                        : r'$\delta_{nom}$',
    'Electronegativity_B_site'         : r'$\chi_B$',
    'B_site_Ionic_Potential'           : r'$\phi_B$',
    'Tolerance_Factor'                 : r'$t$',
    'Size_Mismatch'                    : r'$|R_A - R_B|$',
    'Radius_B_site'                    : r'$R_B$',
    'Radius_A_site'                    : r'$R_A$',
}
imp_vals      = importances.values
imp_names_sym = [feature_symbols.get(f, f) for f in importances.index.tolist()]
bar_colors    = ['#1D4ED8'] + ['#2563EB'] * (len(imp_names_sym) - 1)
ax3.barh(imp_names_sym[::-1], imp_vals[::-1],
         color=bar_colors[::-1], edgecolor='white', linewidth=0.5)
ax3.set_xlabel('Importance Score', fontsize=11)
ax3.set_title('Feature Importances\n(Extra Trees, full-data refit)', fontsize=11, fontweight='bold')
ax3.grid(True, alpha=0.3, axis='x')
ax3.tick_params(axis='y', labelsize=12)

ax4 = fig.add_subplot(gs_fig[1, 0])
metrics       = ['R²', 'RMSE', 'MAE']
model_vals    = [r2,           rmse,          mae]
baseline_vals = [baseline_r2,  baseline_rmse, baseline_mae]
x_pos = np.arange(len(metrics))
width = 0.35
b1 = ax4.bar(x_pos - width/2, model_vals,    width,
             label='ET Nested LOOCV', color=palette['scatter'], edgecolor='white')
b2 = ax4.bar(x_pos + width/2, baseline_vals, width,
             label='Baseline', color='#9CA3AF', edgecolor='white')
ax4.set_xticks(x_pos)
ax4.set_xticklabels(metrics, fontsize=11)
ax4.set_title('Model vs Baseline\n(Mean Predictor)', fontsize=11, fontweight='bold')
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3, axis='y')
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
             f'{h:.2f}', ha='center', va='bottom', fontsize=8)

ax5 = fig.add_subplot(gs_fig[1, 1])
ax5.scatter(y_pred_loo, residuals, color=palette['residual'], alpha=0.72,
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
    'Extra Trees Regressor — Oxide Ion Conductivity  |  Nested LOOCV Evaluation Dashboard',
    fontsize=13, fontweight='bold', y=1.02
)

plt.savefig('ET_evaluation_dashboard_nested_final.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: ET_evaluation_dashboard_nested_final.png")