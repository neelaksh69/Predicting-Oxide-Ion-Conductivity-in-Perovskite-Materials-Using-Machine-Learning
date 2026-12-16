import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, LeaveOneOut, GridSearchCV

df = pd.read_csv("/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/final_compounds.csv")

feature_columns = ['Radius_A_site', 'Radius_B_site', 'Tolerance_Factor',
       'Size_Mismatch', 'delta_nom', 'Electronegativity_A_site',
       'Electronegativity_B_site', 'Electronegativity_Difference_B_O', 'n_A',
       'n_B', 'B_site_Ionic_Potential']

y = df["Is Hex"].to_numpy()

X = df[feature_columns].to_numpy()

param_grid = {
    "n_estimators"     : [200, 300, 500],
    "max_depth"        : [None, 3, 5],
    "min_samples_leaf" : [1, 2, 3]
}

base_clf = RandomForestClassifier(random_state=12, class_weight="balanced")

cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=base_clf,
    param_grid=param_grid,
    cv=cv_inner,
    scoring="f1",
    n_jobs=1
)

grid.fit(X, y)

print("Best params for GridSearchCV: ", grid.best_params_)
print("Best CV score (mean over 5 folds): ", grid.best_score_)

best_clf = grid.best_estimator_

loo = LeaveOneOut()

y_true_all = []
y_pred_all = []
y_prob_all = []

# ─── IMPORTANT: preserve sample order so P(hex) aligns correctly ───────────
sample_indices = []  # ← NEW: track which row each prediction belongs to

for train_idx, test_idx in loo.split(X):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    clf = RandomForestClassifier(
        n_estimators      = best_clf.n_estimators,
        max_depth         = best_clf.max_depth,
        min_samples_leaf  = best_clf.min_samples_leaf,
        random_state      = 42,
        class_weight      = best_clf.class_weight
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[0, 1]

    y_true_all.append(y_test[0])
    y_pred_all.append(y_pred[0])
    y_prob_all.append(y_prob)
    sample_indices.append(test_idx[0])  # ← NEW

y_true_all    = np.array(y_true_all,    dtype=int)
y_pred_all    = np.array(y_pred_all,    dtype=int)
y_prob_all    = np.array(y_prob_all,    dtype=float)
sample_indices = np.array(sample_indices, dtype=int)  # ← NEW

print(y_prob_all.shape)

acc = accuracy_score(y_true_all, y_pred_all)
f1  = f1_score(y_true_all, y_pred_all)
auc = roc_auc_score(y_true_all, y_prob_all) if len(np.unique(y_true_all)) == 2 else np.nan

print(f"LOOCV Accuracy: {acc:.3f}")
print(f"LOOCV F1-score: {f1:.3f}")
print(f"LOOCV ROC AUC:  {auc:.3f}")

from sklearn.metrics import confusion_matrix, classification_report

cm = confusion_matrix(y_true_all, y_pred_all)
cr = classification_report(y_true_all, y_pred_all, target_names=["Cubic", "Hexagonal"])
print(cm)
print(cr)


y_true_all    = np.array(y_true_all,    dtype=int)
y_pred_all    = np.array(y_pred_all,    dtype=int)
y_prob_all    = np.array(y_prob_all,    dtype=float)

# No sort needed — LOO always runs 0,1,2,...,n-1 in order
# Force positional assignment by resetting the Series index explicitly
df = df.reset_index(drop=True)          # ← ensures 0-based index
df["P_hex"] = pd.Series(y_prob_all,     # ← explicit Series with matching index
                         index=df.index)

# ── Verify immediately ──────────────────────────────────────────────────
print("=== P_hex in y_prob_all ===")
print(pd.Series(y_prob_all).describe().round(3))
print(f"Values > 0.5 in y_prob_all : {(y_prob_all > 0.5).sum()}")

print("\n=== P_hex in df (should match exactly) ===")
print(df["P_hex"].describe().round(3))
print(f"Values > 0.5 in df['P_hex']: {(df['P_hex'] > 0.5).sum()}")

# Hard assert — catches misalignment immediately
assert (y_prob_all > 0.5).sum() == (df["P_hex"] > 0.5).sum(), \
    "MISMATCH: df['P_hex'] did not receive y_prob_all correctly!"

print("\n✓ P_hex appended correctly")