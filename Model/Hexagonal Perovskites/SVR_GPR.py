# ============================================================
#  STACKING ENSEMBLE — SVR + GPR
#  Oxide Ion Conductivity | Hexagonal Perovskites Only
#  LOOCV Evaluation | Weighted average meta-learner
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (Matern, ConstantKernel as C,
                                               WhiteKernel)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, KFold, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.svm import SVR
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')

# ── 1. Configuration ──────────────────────────────────────────
DATA_PATH = '/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/final_compounds.csv'

FEATURES = [
    'Radius_B_site', 'Tolerance_Factor', 'delta_nom',
    'B_site_Ionic_Potential', 'Size_Mismatch',
    'Electronegativity_B_site', 'Electronegativity_Difference_B_O',
    'Radius_A_site'
]
TARGET      = 'ln(sigma)'
EXCLUDE_HEX = [
    'Ba3VWO8.5(hexagonal)',
    'Ba3Nb0.9V0.1O8.5(hexagonal)',
    'Ba3Ti0.4W1.6O8.5(hexagonal)'
]

# ── 2. Load data ──────────────────────────────────────────────
df     = pd.read_csv(DATA_PATH)
hex_df = (df[df['Is Hex'] == 1]
          .loc[~df['Compound Name'].isin(EXCLUDE_HEX)]
          .reset_index(drop=True))

print(f"Hexagonal compounds (after exclusions) : {len(hex_df)}")
print(f"Features                               : {len(FEATURES)}")

X         = hex_df[FEATURES].values
y         = hex_df[TARGET].values
compounds = hex_df['Compound Name'].values
n         = len(y)

# ── 3. Hyperparameter grids ───────────────────────────────────
svr_grid = {
    'C'      : [0.01, 0.1, 1, 10, 50],
    'epsilon': [0.05, 0.1, 0.2, 0.5],
    'gamma'  : ['scale', 'auto', 0.1, 0.5],
}

def make_gpr_kernel(n_feat):
    """Fresh ARD Matern 2.5 kernel — one length scale per feature."""
    return (
        C(1.0, (1e-3, 1e3))
        * Matern(length_scale=np.ones(n_feat),
                 length_scale_bounds=(1e-2, 1e2),
                 nu=2.5)
        + WhiteKernel(noise_level=1.0,
                      noise_level_bounds=(1e-3, 10.0))
    )

# ── 4. Nested LOOCV ───────────────────────────────────────────
#
#  Outer loop : LOOCV — each compound is left out once.
#  Inner loop : 5-fold CV on the remaining n-1 samples, used to:
#    (a) tune SVR hyperparameters
#    (b) generate out-of-fold SVR & GPR predictions for weight tuning
#    (c) find optimal ensemble weight w ∈ [0,1] where
#        ensemble = w * SVR_pred + (1-w) * GPR_pred
#
#  No information from the test sample enters any of these steps.

loo      = LeaveOneOut()
inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)

# Storage
svr_preds_loo  = np.zeros(n)
gpr_preds_loo  = np.zeros(n)
ens_preds_loo  = np.zeros(n)
gpr_stds_loo   = np.zeros(n)
best_weights   = []
best_svr_params= []

print("\nRunning nested LOOCV...\n")

for i, (train_idx, test_idx) in enumerate(loo.split(X)):

    X_tr, y_tr = X[train_idx], y[train_idx]
    X_te, y_te = X[test_idx],  y[test_idx]

    # ── Scale on training fold only ───────────────────────────
    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr)
    X_te_sc = sc.transform(X_te)

    # ── (a) Tune SVR via inner 5-fold CV ─────────────────────
    gs = GridSearchCV(SVR(kernel='rbf'), svr_grid,
                      cv=inner_cv, scoring='r2', n_jobs=-1)
    gs.fit(X_tr_sc, y_tr)
    best_svr = gs.best_estimator_
    best_svr_params.append(gs.best_params_)

    # ── (b) Inner OOF predictions for weight search ───────────
    oof_svr = np.zeros(len(y_tr))
    oof_gpr = np.zeros(len(y_tr))

    for inn_tr, inn_val in inner_cv.split(X_tr_sc):
        # SVR OOF
        svr_tmp = SVR(kernel='rbf', **gs.best_params_)
        svr_tmp.fit(X_tr_sc[inn_tr], y_tr[inn_tr])
        oof_svr[inn_val] = svr_tmp.predict(X_tr_sc[inn_val])

        # GPR OOF
        gpr_tmp = GaussianProcessRegressor(
            kernel=make_gpr_kernel(X_tr_sc.shape[1]),
            n_restarts_optimizer=10,
            normalize_y=True, random_state=42
        )
        gpr_tmp.fit(X_tr_sc[inn_tr], y_tr[inn_tr])
        oof_gpr[inn_val] = gpr_tmp.predict(X_tr_sc[inn_val])

    # ── (c) Find best weight w via grid search on OOF ─────────
    best_w, best_inner_r2 = 0.5, -np.inf
    for w in np.arange(0.0, 1.05, 0.05):
        oof_ens = w * oof_svr + (1 - w) * oof_gpr
        score   = r2_score(y_tr, oof_ens)
        if score > best_inner_r2:
            best_inner_r2 = score
            best_w = w
    best_weights.append(best_w)

    # ── Fit final SVR & GPR on full training fold ─────────────
    best_svr.fit(X_tr_sc, y_tr)
    svr_pred = best_svr.predict(X_te_sc)[0]

    gpr_final = GaussianProcessRegressor(
        kernel=make_gpr_kernel(X_tr_sc.shape[1]),
        n_restarts_optimizer=15,
        normalize_y=True, random_state=42
    )
    gpr_final.fit(X_tr_sc, y_tr)
    gpr_pred, gpr_std = gpr_final.predict(X_te_sc, return_std=True)

    # ── Ensemble prediction ───────────────────────────────────
    ens_pred = best_w * svr_pred + (1 - best_w) * gpr_pred[0]

    svr_preds_loo[test_idx] = svr_pred
    gpr_preds_loo[test_idx] = gpr_pred[0]
    ens_preds_loo[test_idx] = ens_pred
    gpr_stds_loo[test_idx]  = gpr_std[0]

    print(f"  [{i+1:>2}/{n}] {str(compounds[test_idx[0]]):<45} "
          f"SVR={svr_pred:.3f}  GPR={gpr_pred[0]:.3f}  "
          f"Ens(w={best_w:.2f})={ens_pred:.3f}  "
          f"actual={y_te[0]:.3f}")

# ── 5. Metrics ────────────────────────────────────────────────
def get_metrics(actual, pred, label):
    r2   = r2_score(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae  = mean_absolute_error(actual, pred)
    print(f"\n── {label} ──")
    print(f"  R²   : {r2:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  Max |Res| : {np.max(np.abs(actual-pred)):.4f}")
    return r2, rmse, mae

y_base     = np.full_like(y, y.mean())
base_rmse  = np.sqrt(mean_squared_error(y, y_base))
base_mae   = mean_absolute_error(y, y_base)
base_r2    = r2_score(y, y_base)
print(f"\n── Baseline (Mean Predictor) ──")
print(f"  R²   : {base_r2:.4f}  RMSE : {base_rmse:.4f}  MAE : {base_mae:.4f}")

svr_r2, svr_rmse, svr_mae = get_metrics(y, svr_preds_loo, "SVR LOOCV")
gpr_r2, gpr_rmse, gpr_mae = get_metrics(y, gpr_preds_loo, "GPR LOOCV")
ens_r2, ens_rmse, ens_mae = get_metrics(y, ens_preds_loo, "Ensemble LOOCV")

print(f"\nMean ensemble weight (w_SVR) across folds : "
      f"{np.mean(best_weights):.3f} ± {np.std(best_weights):.3f}")
print(f"Most frequent SVR C : "
      f"{pd.Series([p['C'] for p in best_svr_params]).value_counts().idxmax()}")

# ── 6. Save predictions ───────────────────────────────────────
residuals_svr = y - svr_preds_loo
residuals_gpr = y - gpr_preds_loo
residuals_ens = y - ens_preds_loo

results_df = pd.DataFrame({
    'Compound'              : compounds,
    'ln_sigma_Actual'       : np.round(y, 4),
    'sigma_Actual (S/cm)'   : np.round(np.exp(y), 6),
    'SVR_Predicted'         : np.round(svr_preds_loo, 4),
    'GPR_Predicted'         : np.round(gpr_preds_loo, 4),
    'GPR_Uncertainty (std)' : np.round(gpr_stds_loo, 4),
    'Ensemble_Predicted'    : np.round(ens_preds_loo, 4),
    'Ensemble_Weight_SVR'   : np.round(best_weights, 3),
    'Residual_SVR'          : np.round(residuals_svr, 4),
    'Residual_GPR'          : np.round(residuals_gpr, 4),
    'Residual_Ensemble'     : np.round(residuals_ens, 4),
    'Abs_Residual_Ensemble' : np.round(np.abs(residuals_ens), 4),
}).sort_values('Compound').reset_index(drop=True)

results_df.to_csv('Ensemble_hex_predictions.csv', index=False)
print("\nSaved: Ensemble_hex_predictions.csv")
print(f"Best SVR Parameters: {best_svr_params}, Best Weights: {best_weights}")

# ── 7. Feature importance (permutation on full fit) ───────────
sc_full = StandardScaler()
X_full_sc = sc_full.fit_transform(X)

svr_full = SVR(kernel='rbf',
               **pd.DataFrame(best_svr_params).mode().iloc[0].to_dict())
svr_full.fit(X_full_sc, y)

perm = permutation_importance(svr_full, X_full_sc, y,
                               n_repeats=50, random_state=42,
                               scoring='r2')
feat_imp = sorted(zip(FEATURES, perm.importances_mean, perm.importances_std),
                  key=lambda x: x[1], reverse=True)

# ── 8. Evaluation plots ───────────────────────────────────────
fig = plt.figure(figsize=(16, 11))
gsfig = gridspec.GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.40)

BLUE  = '#2563EB'; RED  = '#DC2626'
GREEN = '#16A34A'; GRAY = '#6B7280'
PURP  = '#7C3AED'

abs_res_svr = np.abs(residuals_svr)
abs_res_ens = np.abs(residuals_ens)

# ── Plot 1: Ensemble predicted vs actual ──────────────────────
ax1 = fig.add_subplot(gsfig[0, 0])
ax1.scatter(y, ens_preds_loo, color=PURP, edgecolors='white',
            s=80, alpha=0.85, zorder=3, label='Ensemble')
lims = [min(y.min(), ens_preds_loo.min()) - 0.3,
        max(y.max(), ens_preds_loo.max()) + 0.3]
ax1.plot(lims, lims, 'k--', lw=1.2, label='Perfect fit')
ax1.fill_between(lims, [l - ens_rmse for l in lims],
                 [l + ens_rmse for l in lims],
                 alpha=0.12, color=PURP, label=f'±RMSE ({ens_rmse:.2f})')
ax1.set_xlim(lims); ax1.set_ylim(lims)
ax1.set_xlabel('Actual ln(σ)', fontsize=11)
ax1.set_ylabel('Predicted ln(σ)', fontsize=11)
ax1.set_title(f'Ensemble Predicted vs Actual\nR² = {ens_r2:.3f}  |  RMSE = {ens_rmse:.3f}',
              fontsize=11, fontweight='bold')
ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)

# ── Plot 2: GPR with error bars ───────────────────────────────
ax2 = fig.add_subplot(gsfig[0, 1])
ax2.errorbar(y, gpr_preds_loo, yerr=gpr_stds_loo,
             fmt='o', color=RED, ecolor=GRAY,
             elinewidth=1.2, capsize=4, ms=7,
             markeredgecolor='white', zorder=3, label='GPR ± 1σ')
ax2.plot(lims, lims, 'k--', lw=1.2, label='Perfect fit')
ax2.set_xlim(lims); ax2.set_ylim(lims)
ax2.set_xlabel('Actual ln(σ)', fontsize=11)
ax2.set_ylabel('Predicted ln(σ)', fontsize=11)
ax2.set_title(f'GPR Predicted vs Actual\nR² = {gpr_r2:.3f}  |  RMSE = {gpr_rmse:.3f}',
              fontsize=11, fontweight='bold')
ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

# ── Plot 3: Model comparison bar ─────────────────────────────
ax3 = fig.add_subplot(gsfig[0, 2])
model_labels = ['Baseline', 'SVR', 'GPR', 'Ensemble']
rmse_vals    = [base_rmse, svr_rmse, gpr_rmse, ens_rmse]
mae_vals     = [base_mae,  svr_mae,  gpr_mae,  ens_mae]
bar_colors   = ['#9CA3AF', BLUE, RED, PURP]
x_pos = np.arange(4); width = 0.35
b1 = ax3.bar(x_pos - width/2, rmse_vals, width, label='RMSE',
             color=bar_colors, edgecolor='white')
b2 = ax3.bar(x_pos + width/2, mae_vals,  width, label='MAE',
             color=[c + '99' for c in bar_colors], edgecolor='white')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(model_labels, fontsize=10)
ax3.set_title('Model Comparison\n(lower = better)',
              fontsize=11, fontweight='bold')
ax3.axhline(base_rmse, color='gray', linestyle='--',
            linewidth=0.8, label='Baseline RMSE')
ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3, axis='y')
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2, h + 0.003,
             f'{h:.3f}', ha='center', va='bottom', fontsize=7)

# ── Plot 4: SVR vs Ensemble per-compound scatter ──────────────
ax4 = fig.add_subplot(gsfig[1, 0])
ax4.scatter(abs_res_svr, abs_res_ens, color=PURP, alpha=0.85,
            edgecolors='white', linewidths=0.5, s=90)
lim_r = max(abs_res_svr.max(), abs_res_ens.max()) + 0.05
ax4.plot([0, lim_r], [0, lim_r], 'k--', linewidth=1.0)
ax4.fill_between([0, lim_r], [0, lim_r], [lim_r, lim_r],
                 alpha=0.06, color='green', label='Ensemble better')
ax4.fill_between([0, lim_r], [0, 0], [0, lim_r],
                 alpha=0.06, color='red', label='SVR better')
ax4.set_xlabel('|Residual| SVR', fontsize=11)
ax4.set_ylabel('|Residual| Ensemble', fontsize=11)
ax4.set_title('SVR vs Ensemble Per-compound\n(below diagonal = Ensemble wins)',
              fontsize=11, fontweight='bold')
ax4.legend(fontsize=8); ax4.grid(True, alpha=0.3)

# ── Plot 5: Feature importance ────────────────────────────────
ax5 = fig.add_subplot(gsfig[1, 1])
feat_names = [f.replace('_', ' ') for f, _, _ in feat_imp]
feat_vals  = [v for _, v, _ in feat_imp]
feat_stds  = [s for _, _, s in feat_imp]
bar_cols   = [GREEN if v > 0 else RED for v in feat_vals]
ax5.barh(feat_names[::-1], feat_vals[::-1],
         xerr=feat_stds[::-1], color=bar_cols[::-1],
         edgecolor='white', capsize=3)
ax5.axvline(0, color='black', lw=1)
ax5.set_xlabel('Permutation Importance (ΔR²)', fontsize=11)
ax5.set_title('Feature Importance\n(Permutation, SVR full fit)',
              fontsize=11, fontweight='bold')
ax5.grid(True, axis='x', alpha=0.3)

# ── Plot 6: Per-compound ensemble absolute residual ───────────
ax6 = fig.add_subplot(gsfig[1, 2])
sorted_idx = np.argsort(abs_res_ens)[::-1]
bar_c = ['#DC2626' if r >= 1.0 else
         ('#D97706' if r >= 0.5 else '#16A34A')
         for r in abs_res_ens[sorted_idx]]
short_names = [str(compounds[j]).replace('(hexagonal)', '').strip()[:18]
               for j in sorted_idx]
ax6.barh(range(n), abs_res_ens[sorted_idx],
         color=bar_c, edgecolor='white', linewidth=0.5)
ax6.set_yticks(range(n))
ax6.set_yticklabels(short_names, fontsize=7.5)
ax6.axvline(0.5, color='orange', linestyle='--',
            linewidth=1.0, label='Moderate (0.5)')
ax6.axvline(1.0, color='red', linestyle='--',
            linewidth=1.0, label='Poor (1.0)')
ax6.set_xlabel('|Residual| Ensemble (ln scale)', fontsize=11)
ax6.set_title('Per-compound Absolute Residual\n(Ensemble)',
              fontsize=11, fontweight='bold')
ax6.legend(fontsize=8); ax6.grid(True, alpha=0.3, axis='x')

fig.suptitle(
    'SVR + GPR Stacking Ensemble — Hexagonal Perovskites  |  LOOCV Dashboard',
    fontsize=13, fontweight='bold', y=1.02
)
plt.savefig('Ensemble_hex_evaluation_dashboard_0.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: Ensemble_hex_evaluation_dashboard_0.png")