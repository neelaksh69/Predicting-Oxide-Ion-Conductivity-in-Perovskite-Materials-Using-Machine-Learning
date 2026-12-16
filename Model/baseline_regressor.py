import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import mean_absolute_error

# -------------------------
# 1. Clean dataset
# -------------------------
df = pd.read_csv("/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Model/final_compounds_with_Phex.csv")

target = 'ln(sigma)'


features = [
    'Radius_B_site','Tolerance_Factor', 'Radius_A_site', 'delta_nom', 'B_site_Ionic_Potential',
    'Size_Mismatch','Electronegativity_B_site', 'Electronegativity_Difference_B_O',]

df_model = df[features + [target, "Is Hex"]].copy()


# Split cubic and hexagonal
cubic_df = df_model[df_model['Is Hex'] == 0]
hex_df = df_model[df_model['Is Hex'] == 1]

X_hex = hex_df.drop(columns=[target])
y_hex = hex_df[target]

X_cubic = cubic_df.drop(columns=[target])
y_cubic = cubic_df[target]

# -------------------------
# 2. Model pipeline
# -------------------------

model = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=2,
        random_state=42
    ))
])

# -------------------------
# 3. LOOCV on hexagonal
# -------------------------

loo = LeaveOneOut()

predictions = []
actuals = []

for train_idx, test_idx in loo.split(X_hex):
    
    # Hex split
    X_hex_train = X_hex.iloc[train_idx]
    y_hex_train = y_hex.iloc[train_idx]
    
    X_hex_test = X_hex.iloc[test_idx]
    y_hex_test = y_hex.iloc[test_idx]
    
    # Combine cubic + hex_train
    X_train = pd.concat([X_cubic, X_hex_train])
    y_train = pd.concat([y_cubic, y_hex_train])
    
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_hex_test)
    
    predictions.append(y_pred[0])
    actuals.append(y_hex_test.values[0])

# -------------------------
# 4. Evaluation
# -------------------------

rmse = np.sqrt(mean_squared_error(actuals, predictions))
r2 = r2_score(actuals, predictions)

print("LOOCV Performance (Hexagonal):")
print(f"RMSE: {rmse:.4f}")
print(f"R²: {r2:.4f}")

# Convert to array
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