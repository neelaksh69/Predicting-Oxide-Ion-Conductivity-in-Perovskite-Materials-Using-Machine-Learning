import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneOut
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# -------------------------
# 1. Dataset
# -------------------------
df = pd.read_csv("/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Model/final_compounds_with_Phex.csv")
target = 'ln(sigma)'

# Use ONLY hexagonal data
hex_df = df[df['Is Hex'] == 1].reset_index(drop=True)

# 🔴 IMPORTANT: use small feature set
features = [
    'Radius_B_site','Tolerance_Factor', 'Radius_A_site', 'delta_nom',
    'Size_Mismatch','Electronegativity_B_site', 'Electronegativity_Difference_B_O',]


X = hex_df[features]
y = hex_df[target]

# -------------------------
# 2. LOOCV
# -------------------------

loo = LeaveOneOut()

predictions = []
actuals = []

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
    # 4. Model
    # -------------------------
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred = model.predict(X_test_scaled)

    predictions.append(y_pred[0])
    actuals.append(y_test.values[0])

# -------------------------
# 5. Evaluation
# -------------------------

rmse = np.sqrt(mean_squared_error(actuals, predictions))
mae = mean_absolute_error(actuals, predictions)
r2 = r2_score(actuals, predictions)

print("Linear Regression (LOOCV - Hexagonal Only):")
print(f"RMSE: {rmse:.4f}")
print(f"MAE : {mae:.4f}")
print(f"R²  : {r2:.4f}")

# Results
results = pd.DataFrame({
    'Actual': actuals,
    'Predicted': predictions
})

print(results)

actuals_arr = np.array(actuals)

# Mean prediction (global mean of actuals)
mean_value = np.mean(actuals_arr)
mean_predictions = np.full_like(actuals_arr, mean_value)

# Metrics
rmse_mean = np.sqrt(mean_squared_error(actuals_arr, mean_predictions))
mae_mean = mean_absolute_error(actuals_arr, mean_predictions)

print("Mean Baseline Performance:")
print(f"Mean value: {mean_value:.4f}")
print(f"RMSE: {rmse_mean:.4f}")
print(f"MAE : {mae_mean:.4f}")