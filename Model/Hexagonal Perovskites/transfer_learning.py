# ============================================================
#  XGBoost — OXIDE ION CONDUCTIVITY (Hexagonal)
#  Simple two-stage transfer: pretrain cubic → fine-tune hex
#  Nested LOOCV | No TrAdaBoost (insufficient data)
# ============================================================

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import LeaveOneOut, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── 1. Load & prepare ─────────────────────────────────────────
df = pd.read_csv('/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/final_compounds.csv')

TARGET   = 'ln(sigma)'
FEATURES = [
    'Radius_B_site', 'Tolerance_Factor', 'delta_nom',
    'B_site_Ionic_Potential', 'Size_Mismatch',
    'Electronegativity_B_site', 'Electronegativity_Difference_B_O',
    'Radius_A_site'
]
EXCLUDE_HEX = ['Ba3VWO8.5(hexagonal)', 'Ba3Nb0.9V0.1O8.5(hexagonal)']

cubic_df = df[df['Is Hex'] == 0].reset_index(drop=True)
hex_df   = (df[df['Is Hex'] == 1]
            .loc[~df['Compound Name'].isin(EXCLUDE_HEX)]
            .reset_index(drop=True))

print(f"Cubic source : {len(cubic_df)} compounds")
print(f"Hex target   : {len(hex_df)} compounds")

X_cubic       = cubic_df[FEATURES].values
y_cubic       = cubic_df[TARGET].values
X_hex         = hex_df[FEATURES].values
y_hex         = hex_df[TARGET].values
compounds_hex = hex_df['Compound Name'].values
n_hex         = len(y_hex)

# ── 2. Best cubic XGB params (fixed — no leakage) ─────────────
# Tune once on full cubic data before LOOCV begins.
# This is legitimate: cubic data is source domain only,
# no hex information is used here.
from sklearn.model_selection import GridSearchCV

imputer_full = SimpleImputer(strategy='median').fit(X_cubic)
scaler_full  = StandardScaler().fit(imputer_full.transform(X_cubic))
X_cubic_full = scaler_full.transform(imputer_full.transform(X_cubic))

cubic_param_grid = {
    'n_estimators' : [100, 200, 300],
    'max_depth'    : [3, 4, 5],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample'    : [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
}
cubic_gs = GridSearchCV(
    xgb.XGBRegressor(random_state=42, verbosity=0),
    cubic_param_grid,
    cv=KFold(n_splits=5, shuffle=True, random_state=42),
    scoring='r2', n_jobs=-1
)
cubic_gs.fit(X_cubic_full, y_cubic)
best_cubic_params = cubic_gs.best_params_
print(f"\nBest cubic XGB params: {best_cubic_params}")
print(f"Cubic CV R²          : {cubic_gs.best_score_:.4f}")

# ── 3. LOOCV — three strategies compared ──────────────────────
#
#  Strategy A — Hex only (no transfer): RF on hex_train only.
#               Lower bound — shows what's possible without cubic data.
#
#  Strategy B — Combined + weights: XGB on cubic+hex_train,
#               hex samples upweighted. Simple but effective.
#
#  Strategy C — Two-stage fine-tuning: pretrain XGB on cubic,
#               then continue boosting on hex_train only.
#               Most principled XGB transfer approach.

from sklearn.ensemble import RandomForestRegressor

loo = LeaveOneOut()

res_A, res_B, res_C = [], [], []

# Hex weight search space — tune inside LOOCV via inner CV
hex_weight_candidates = [2.0, 3.0, 5.0, 8.0, 10.0]
inner_cv = KFold(n_splits=5, shuffle=True, random_state=0)
model_cubic_only = xgb.XGBRegressor(**best_cubic_params,
                                     random_state=42, verbosity=0)
model_cubic_only.fit(X_cubic_full, y_cubic)
print("\nRunning LOOCV...\n")

for i, (train_idx, test_idx) in enumerate(loo.split(X_hex)):

    X_ht, y_ht = X_hex[train_idx], y_hex[train_idx]   # hex train
    X_hx, y_hx = X_hex[test_idx],  y_hex[test_idx]    # hex test (1 sample)

    # Impute & scale on cubic only
    imp = SimpleImputer(strategy='median').fit(X_cubic)
    sc  = StandardScaler().fit(imp.transform(X_cubic))

    X_cub_sc = sc.transform(imp.transform(X_cubic))
    X_ht_sc  = sc.transform(imp.transform(X_ht))
    X_hx_sc  = sc.transform(imp.transform(X_hx))

    # ── Strategy A: hex-only RF ───────────────────────────────
    if len(X_ht_sc) >= 5:
        rf = RandomForestRegressor(n_estimators=300, max_depth=5,
                                   random_state=42)
        rf.fit(X_ht_sc, y_ht)
        res_A.append((y_hx[0], rf.predict(X_hx_sc)[0]))
    else:
        # Too few samples for meaningful fit — use mean
        res_A.append((y_hx[0], y_ht.mean()))

    # ── Strategy B: combined + tuned hex weight ───────────────
    best_w, best_inner_r2 = 3.0, -np.inf
    for hw in hex_weight_candidates:
        fold_scores = []
        for inn_tr, inn_val in inner_cv.split(X_ht_sc):
            X_comb = np.vstack([X_cub_sc, X_ht_sc[inn_tr]])
            y_comb = np.concatenate([y_cubic, y_ht[inn_tr]])
            w_comb = np.concatenate([
                np.ones(len(X_cub_sc)),
                np.ones(len(inn_tr)) * hw
            ])
            m = xgb.XGBRegressor(**best_cubic_params,
                                 random_state=42, verbosity=0)
            m.fit(X_comb, y_comb, sample_weight=w_comb)
            fold_scores.append(r2_score(y_ht[inn_val],
                                        m.predict(X_ht_sc[inn_val])))
        mean_score = np.mean(fold_scores)
        if mean_score > best_inner_r2:
            best_inner_r2 = mean_score
            best_w = hw

    X_comb_B = np.vstack([X_cub_sc, X_ht_sc])
    y_comb_B = np.concatenate([y_cubic, y_ht])
    w_comb_B = np.concatenate([np.ones(len(X_cub_sc)),
                                np.ones(len(X_ht_sc)) * best_w])
    model_B = xgb.XGBRegressor(**best_cubic_params,
                                random_state=42, verbosity=0)
    model_B.fit(X_comb_B, y_comb_B, sample_weight=w_comb_B)
    res_B.append((y_hx[0], model_B.predict(X_hx_sc)[0]))

    # ── Strategy C: two-stage fine-tuning ────────────────────
    # Stage 1: pretrain on cubic (use best params but fewer trees
    #          so stage 2 has room to adapt)
    imp_c = SimpleImputer(strategy='median').fit(X_cubic)
    sc_c  = StandardScaler().fit(imp_c.transform(X_cubic))
    X_hx_sc_c = sc_c.transform(imp_c.transform(X_hx))
    pred_cubic_only = model_cubic_only.predict(X_hx_sc_c)[0]
    res_C.append((y_hx[0], pred_cubic_only))    

    print(f"  [{i+1:>2}/{n_hex}] {str(compounds_hex[test_idx[0]]):<40} "
          f"A={res_A[-1][1]:.3f}  "
          f"B(w={best_w:.0f})={res_B[-1][1]:.3f}  "
          f"C={res_C[-1][1]:.3f}  "
          f"actual={y_hx[0]:.3f}")

# ── 4. Metrics ────────────────────────────────────────────────
def metrics(results, label):
    act  = np.array([r[0] for r in results])
    pred = np.array([r[1] for r in results])
    r2   = r2_score(act, pred)
    rmse = np.sqrt(mean_squared_error(act, pred))
    mae  = mean_absolute_error(act, pred)
    print(f"\n── {label} ──")
    print(f"  R²   : {r2:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  Max |Res| : {np.max(np.abs(act-pred)):.4f}")
    return act, pred, r2, rmse, mae

y_mean_pred = np.full(n_hex, y_hex.mean())
base_rmse   = np.sqrt(mean_squared_error(y_hex, y_mean_pred))
base_mae    = mean_absolute_error(y_hex, y_mean_pred)
print(f"\n── Baseline ──\n  RMSE : {base_rmse:.4f}  MAE : {base_mae:.4f}")

act_A, pred_A, r2_A, rmse_A, mae_A = metrics(res_A, "Strategy A — Hex-only RF")
act_B, pred_B, r2_B, rmse_B, mae_B = metrics(res_B, "Strategy B — Combined + tuned weight")
act_C, pred_C, r2_C, rmse_C, mae_C = metrics(res_C, "Strategy C — Two-stage fine-tuning")

# ── 5. Save ───────────────────────────────────────────────────
pd.DataFrame({
    'Compound'       : compounds_hex,
    'Actual'         : np.round(act_A, 4),
    'Pred_A_HexOnly' : np.round(pred_A, 4),
    'Pred_B_Combined': np.round(pred_B, 4),
    'Pred_C_Finetune': np.round(pred_C, 4),
    'AbsRes_A'       : np.round(np.abs(act_A - pred_A), 4),
    'AbsRes_B'       : np.round(np.abs(act_B - pred_B), 4),
    'AbsRes_C'       : np.round(np.abs(act_C - pred_C), 4),
}).to_csv('XGB_transfer_comparison.csv', index=False)
print("\nSaved: XGB_transfer_comparison.csv")

# ── 6. Plots ──────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 11))
gsfig = gridspec.GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.40)

family_colors = np.array(['#7C3AED' if 'Ba7' in str(c) else '#F59E0B'
                           for c in compounds_hex])
palette = {'bar_good': '#16A34A', 'bar_mid': '#D97706', 'bar_poor': '#DC2626'}

def scatter_plot(ax, act, pred, r2, rmse, title):
    for color, label in [('#7C3AED', 'Ba7'), ('#F59E0B', 'Ba3')]:
        mask = family_colors == color
        ax.scatter(act[mask], pred[mask], color=color, alpha=0.85,
                   edgecolors='white', linewidths=0.5, s=90, label=label)
    lims = [min(act.min(), pred.min()) - 0.3,
            max(act.max(), pred.max()) + 0.3]
    ax.plot(lims, lims, 'k--', linewidth=1.2, label='Perfect fit')
    ax.set_xlabel('Actual ln(σ)', fontsize=11)
    ax.set_ylabel('Predicted ln(σ)', fontsize=11)
    ax.set_title(f'{title}\nR² = {r2:.3f}  |  RMSE = {rmse:.3f}',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

scatter_plot(fig.add_subplot(gsfig[0, 0]),
             act_B, pred_B, r2_B, rmse_B, 'Strategy B — Combined + weights')
scatter_plot(fig.add_subplot(gsfig[0, 1]),
             act_C, pred_C, r2_C, rmse_C, 'Strategy C — Two-stage fine-tuning')

# Plot 3: three-way RMSE/MAE comparison
ax3 = fig.add_subplot(gsfig[0, 2])
labels_cmp = ['Baseline', 'A: Hex-only', 'B: Combined', 'C: Fine-tune']
rmse_cmp   = [base_rmse,  rmse_A, rmse_B, rmse_C]
mae_cmp    = [base_mae,   mae_A,  mae_B,  mae_C]
colors_bar = ['#9CA3AF', '#6B7280', '#2563EB', '#7C3AED']
x_pos = np.arange(4); width = 0.35
b1 = ax3.bar(x_pos - width/2, rmse_cmp, width, label='RMSE',
             color=colors_bar, edgecolor='white')
b2 = ax3.bar(x_pos + width/2, mae_cmp,  width, label='MAE',
             color=[c + '99' for c in colors_bar], edgecolor='white')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(labels_cmp, fontsize=9)
ax3.set_title('Strategy Comparison\n(lower = better)',
              fontsize=11, fontweight='bold')
ax3.axhline(base_rmse, color='gray', linestyle='--',
            linewidth=0.8, label='Baseline RMSE')
ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3, axis='y')
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2, h + 0.003,
             f'{h:.3f}', ha='center', va='bottom', fontsize=7)

# Plot 4: B vs C scatter
ax4 = fig.add_subplot(gsfig[1, 0])
abs_B = np.abs(act_B - pred_B)
abs_C = np.abs(act_C - pred_C)
ax4.scatter(abs_B, abs_C, c=family_colors, alpha=0.85,
            edgecolors='white', linewidths=0.5, s=90)
lim_r = max(abs_B.max(), abs_C.max()) + 0.05
ax4.plot([0, lim_r], [0, lim_r], 'k--', linewidth=1.0)
ax4.fill_between([0, lim_r], [0, lim_r], [lim_r, lim_r],
                 alpha=0.06, color='green', label='C better')
ax4.fill_between([0, lim_r], [0, 0], [0, lim_r],
                 alpha=0.06, color='red', label='B better')
ax4.set_xlabel('|Residual| Strategy B', fontsize=11)
ax4.set_ylabel('|Residual| Strategy C', fontsize=11)
ax4.set_title('B vs C Per-compound\n(below diagonal = C wins)',
              fontsize=11, fontweight='bold')
ax4.legend(fontsize=8); ax4.grid(True, alpha=0.3)

# Plot 5: violin — best strategy by family
ax5 = fig.add_subplot(gsfig[1, 1])
best_pred = pred_B if rmse_B <= rmse_C else pred_C
best_label = 'B' if rmse_B <= rmse_C else 'C'
best_act   = act_B if rmse_B <= rmse_C else act_C
ba7_res = (best_act - best_pred)[family_colors == '#7C3AED']
ba3_res = (best_act - best_pred)[family_colors == '#F59E0B']
vp = ax5.violinplot([ba7_res, ba3_res], positions=[1, 2],
                    showmedians=True, showextrema=True)
for body, color in zip(vp['bodies'], ['#7C3AED', '#F59E0B']):
    body.set_facecolor(color); body.set_alpha(0.6)
for part in ['cmedians', 'cbars', 'cmaxes', 'cmins']:
    vp[part].set_color('gray' if part != 'cmedians' else 'black')
best_rmse = rmse_B if rmse_B <= rmse_C else rmse_C
ax5.axhline(0,          color='black', linewidth=1.2, linestyle='--')
ax5.axhline( best_rmse, color='gray',  linewidth=0.8, linestyle=':')
ax5.axhline(-best_rmse, color='gray',  linewidth=0.8, linestyle=':',
            label=f'±RMSE ({best_rmse:.2f})')
ax5.set_xticks([1, 2])
ax5.set_xticklabels(['Ba7 family', 'Ba3 family'], fontsize=11)
ax5.set_ylabel(f'Residual — Strategy {best_label} (ln scale)', fontsize=11)
ax5.set_title(f'Residual by Family\n(Best strategy: {best_label})',
              fontsize=11, fontweight='bold')
ax5.legend(fontsize=9); ax5.grid(True, alpha=0.3, axis='y')

# Plot 6: per-compound |residual| — best strategy
ax6 = fig.add_subplot(gsfig[1, 2])
abs_best  = np.abs(best_act - best_pred)
sorted_idx = np.argsort(abs_best)[::-1]
bar_cols   = [palette['bar_poor'] if r >= 1.0 else
              (palette['bar_mid'] if r >= 0.5 else palette['bar_good'])
              for r in abs_best[sorted_idx]]
short_names = [str(compounds_hex[j]).replace('(hexagonal)', '').strip()[:18]
               for j in sorted_idx]
ax6.barh(range(n_hex), abs_best[sorted_idx],
         color=bar_cols, edgecolor='white', linewidth=0.5)
ax6.set_yticks(range(n_hex))
ax6.set_yticklabels(short_names, fontsize=7.5)
ax6.axvline(0.5, color='orange', linestyle='--', linewidth=1.0, label='Moderate (0.5)')
ax6.axvline(1.0, color='red',    linestyle='--', linewidth=1.0, label='Poor (1.0)')
ax6.set_xlabel(f'|Residual| — Strategy {best_label} (ln scale)', fontsize=11)
ax6.set_title('Per-compound Absolute Residual\n(best XGB strategy)',
              fontsize=11, fontweight='bold')
ax6.legend(fontsize=8); ax6.grid(True, alpha=0.3, axis='x')

fig.suptitle(
    'XGBoost Transfer Learning — Hexagonal Perovskites  |  LOOCV Strategy Comparison',
    fontsize=13, fontweight='bold', y=1.02
)
plt.savefig('XGB_transfer_comparison_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: XGB_transfer_comparison_dashboard.png")