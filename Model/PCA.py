import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# -------------------------
# 1. Data (hex only)
# -------------------------
df = pd.read_csv("/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Model/final_compounds_with_Phex.csv")

target = 'ln(sigma)'

hex_df = df[df['Is Hex'] == 1].reset_index(drop=True)

selected_features = [
    'Tolerance_Factor',
    'Radius_B_site',
    'Electronegativity_Difference_B_O',
    'B_site_Ionic_Potential',
    'P_hex'
]

X = hex_df[selected_features]
y = hex_df[target].values

# -------------------------
# 2. Preprocessing
# -------------------------

imputer = SimpleImputer(strategy='median')
scaler = StandardScaler()

X_scaled = scaler.fit_transform(imputer.fit_transform(X))

# -------------------------
# 3. PCA (1 component)
# -------------------------

pca = PCA(n_components=1)
PC1 = pca.fit_transform(X_scaled).flatten()

print("Explained variance by PC1:", pca.explained_variance_ratio_[0])

# -------------------------
# 4. Sort for smooth plotting
# -------------------------

idx = np.argsort(PC1)
PC1_sorted = PC1[idx]
y_sorted = y[idx]

# -------------------------
# 5. Fit curve (polynomial)
# -------------------------

# Try degree 2 (can change to 1 or 3)
coeffs = np.polyfit(PC1_sorted, y_sorted, deg=2)
y_fit = np.polyval(coeffs, PC1_sorted)

# -------------------------
# 6. Plot
# -------------------------

plt.figure()

# Scatter
plt.scatter(PC1, y)

# Trend curve
plt.plot(PC1_sorted, y_fit)

plt.xlabel("PC1")
plt.ylabel("ln(sigma)")
plt.title("PC1 vs ln(sigma) with Trend Curve")

plt.show()