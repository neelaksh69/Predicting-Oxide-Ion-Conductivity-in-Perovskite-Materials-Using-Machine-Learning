import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import LeaveOneOut
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.inspection import permutation_importance
# -------------------------
# 1. Clean dataset
# -------------------------

df = pd.read_csv("/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/final_compounds.csv")
target = 'ln(sigma)'

drop_cols = [ 'No Oxygen Part',
    'A1_site_element', 'A1_site_formula', 'Charge_A1', 'Radius_A1',
    'B1_site_element', 'B1_site_formula', 'Charge_B1', 'Radius_B1',
    'A2_site_element', 'A2_site_formula', 'Charge_A2', 'Radius_A2',
    'B2_site_element', 'B2_site_formula', 'Charge_B2', 'Radius_B2',
    'A3_site_element', 'A3_site_formula', 'Charge_A3', 'Radius_A3',
    'B3_site_element', 'B3_site_formula', 'Charge_B3', 'Radius_B3'
]

df_model = df.drop(columns=drop_cols).copy()

compounds  = df_model['Compound Name'].values
EXCLUDE_HEX = ['Ba3VWO8.5(hexagonal)', 'Ba3Nb0.9V0.1O8.5(hexagonal)', 'Ba3Ti0.4W1.6O8.5(hexagonal)']

hex_df   = (df_model[df_model['Is Hex'] == 1]
            .loc[~df_model['Compound Name'].isin(EXCLUDE_HEX)]
            .reset_index(drop=True))
# 🔴 IMPORTANT: Use reduced feature set (you selected earlier)
selected_features = [
    'Radius_B_site',
    'Tolerance_Factor',
    'Radius_A_site',
    'delta_nom',
    'B_site_Ionic_Potential',
    'Size_Mismatch',
    'Electronegativity_B_site',
    'Electronegativity_Difference_B_O',
]

X = hex_df[selected_features]
y = hex_df[target]




# -------------------------
# 2. LOOCV
# -------------------------

loo = LeaveOneOut()

predictions = []
actuals = []
gpr_stds = []
for train_idx, test_idx in loo.split(X):

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    # -------------------------
    # 3. Preprocessing
    # -------------------------
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()

    X_train_imp = imputer.fit_transform(X_train)
    X_train_scaled = scaler.fit_transform(X_train_imp)

    X_test_scaled = scaler.transform(imputer.transform(X_test))

    # -------------------------
    # 4. GPR Model
    # -------------------------
    ard_kernel = (
    C(1.0, (1e-3, 1e3))
    * RBF(length_scale=np.ones(8),         
          length_scale_bounds=(1e-2, 1e2))
    + WhiteKernel(noise_level=1.0,
                  noise_level_bounds=(1e-3, 10.0)))

    model = GaussianProcessRegressor(
        kernel=ard_kernel,
        n_restarts_optimizer=10,
        normalize_y=True,
        random_state=42
    )

    # Train
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred, y_std = model.predict(X_test_scaled, return_std=True)
    p, s = model.predict(X_test_scaled, return_std=True)
    gpr_stds.append(s[0])

    predictions.append(y_pred[0])
    actuals.append(y_test.values[0])

# -------------------------
# 5. Evaluation
# -------------------------

rmse = np.sqrt(mean_squared_error(actuals, predictions))
mae = mean_absolute_error(actuals, predictions)
r2 = r2_score(actuals, predictions)

print("GPR (LOOCV - Hexagonal Only):")
print(f"RMSE: {rmse:.4f}")
print(f"MAE : {mae:.4f}")
print(f"R²  : {r2:.4f}")

# Detailed results
results = pd.DataFrame({
    'Actual': actuals,
    'Predicted': predictions
})

print(results)



# Convert to array
actuals_arr = np.array(actuals)
sigma_actual = np.exp(y)
sigma_pred   = np.exp(np.clip(predictions, -20, 20))
residuals    = actuals_arr - predictions
abs_res      = np.abs(residuals)

# Mean prediction (global mean of actuals)
mean_value = np.mean(actuals_arr)
mean_predictions = np.full_like(actuals_arr, mean_value)

# Metrics
rmse_mean = np.sqrt(mean_squared_error(actuals_arr, mean_predictions))
mae_mean = mean_absolute_error(actuals_arr, mean_predictions)

y_mean_pred   = np.full_like(y, y.mean())
baseline_rmse = np.sqrt(mean_squared_error(y, y_mean_pred))
baseline_mae  = mean_absolute_error(y, y_mean_pred)
baseline_r2   = r2_score(y, y_mean_pred)

print("\n── Baseline (Mean Predictor) ─────────────────────────────")
print(f"  R²   : {baseline_r2:.4f}")
print(f"  RMSE : {baseline_rmse:.4f}")
print(f"  MAE  : {baseline_mae:.4f}")


fig = plt.subplots(figsize=(18, 10))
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
ax1.scatter(y, predictions, color=palette['scatter'], alpha=0.78,
            edgecolors='white', linewidths=0.5, s=75)
lims = [min(y.min(), np.array(predictions).min()) - 0.5,
        max(y.max(), np.array(predictions).max()) + 0.5]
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
ax3.scatter(gpr_stds, abs_res, color='#7C3AED', alpha=0.75,
            edgecolors='white', linewidths=0.5, s=75)
z  = np.polyfit(gpr_stds, abs_res, 1)
xr = np.linspace(np.array(gpr_stds).min(), np.array(gpr_stds).max(), 100)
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
ax5.scatter(predictions, residuals, color=palette['residual'], alpha=0.72,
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
top_n      = min(12, len(compounds) )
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
    'GPR — Oxide Ion Conductivity (Hexagonal Perovskites)  |  Nested LOOCV Evaluation Dashboard',
    fontsize=13, fontweight='bold', y=1.02
)

plt.savefig('GPR_hex_evaluation_dashboard_1.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: GPR_hex_evaluation_dashboard_1.png")