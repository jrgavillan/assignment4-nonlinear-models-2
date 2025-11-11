# -*- coding: utf-8 -*-
"""
Abalone Regression: Beyond Linearity
Applies nonlinear techniques (polynomial, step functions, splines, GAM-like features)
alongside ensemble models (Random Forest, Gradient Boosting)
"""
import sklearn, numpy as np
print("sklearn:", sklearn.__version__, "numpy:", np.__version__)

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.preprocessing import OrdinalEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance

import statsmodels.api as sm
import statsmodels.stats.api as sms

# ---------- utility ----------
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

SCORERS = {
    "r2": make_scorer(r2_score),
    "rmse": make_scorer(rmse, greater_is_better=False),
    "mae": make_scorer(mean_absolute_error, greater_is_better=False),
}

def safe_exists(p):
    if not p.exists():
        raise FileNotFoundError(f"Missing file: {p}")

# ---------- nonlinearity engineering ----------
def add_polynomial_features(X, numeric_cols, degree=2):
    """Add polynomial terms to numeric features"""
    X_poly = X.copy()
    for col in numeric_cols:
        for d in range(2, degree + 1):
            X_poly[f"{col}_pow{d}"] = X[col] ** d
    return X_poly

def add_step_functions(X, numeric_cols, n_quantiles=4):
    """Convert numeric features into quantile-based step functions"""
    X_step = X.copy()
    for col in numeric_cols:
        quantile_cuts = pd.qcut(X[col], q=n_quantiles, labels=False, duplicates='drop')
        for q in range(quantile_cuts.max() + 1):
            X_step[f"{col}_Q{q}"] = (quantile_cuts == q).astype(int)
    return X_step

def add_spline_basis(X, numeric_cols, n_knots=3):
    """Add cubic spline basis functions (simplified cubic knot approach)"""
    X_spline = X.copy()
    for col in numeric_cols:
        # Calculate knot positions at quantiles
        knots = np.quantile(X[col], np.linspace(0, 1, n_knots + 2))[1:-1]
        
        # Add squared and cubic terms
        X_spline[f"{col}_sq"] = X[col] ** 2
        X_spline[f"{col}_cube"] = X[col] ** 3
        
        # Add cubic knot basis functions
        for i, knot in enumerate(knots):
            diff = X[col] - knot
            X_spline[f"{col}_knot{i}"] = np.where(diff > 0, diff ** 3, 0)
    return X_spline

def add_interactions(X, numeric_cols):
    """Add interaction terms between numeric features"""
    X_inter = X.copy()
    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            col1, col2 = numeric_cols[i], numeric_cols[j]
            X_inter[f"{col1}_x_{col2}"] = X[col1] * X[col2]
    return X_inter

# ---------- main ----------
def main():
    print("Started…")

    # Load data
    DOWNLOADS = Path(r"C:\Users\jrgav\Downloads")
    train_path = DOWNLOADS / "train.csv"
    test_path  = DOWNLOADS / "test.csv"
    safe_exists(train_path)
    safe_exists(test_path)

    train = pd.read_csv(train_path)
    test  = pd.read_csv(test_path)

    # Identify columns
    id_col = "id" if "id" in test.columns else ("Id" if "Id" in test.columns else None)
    target_col = "Rings" if "Rings" in train.columns else None
    if target_col is None:
        raise ValueError("Target column 'Rings' not found in training data.")

    # Prepare features and target
    X = train.drop(columns=[target_col])
    y = train[target_col].astype(float)
    X_test = test.copy()

    # Identify feature types
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    print(f"Categorical columns: {cat_cols}")
    print(f"Numeric columns: {num_cols}")

    # Train/validation split
    RSEED = 42
    N_SPLITS = 5
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=RSEED)
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RSEED)

    # ===== MODEL 1: BASELINE ENSEMBLE =====
    print("\n" + "="*60)
    print("MODEL 1: BASELINE ENSEMBLE (RF + GB)")
    print("="*60)

    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop"
    )

    rf = Pipeline(steps=[
        ("prep", preprocess),
        ("model", RandomForestRegressor(
            n_estimators=200, max_depth=None, min_samples_split=2, min_samples_leaf=1,
            max_features="sqrt", random_state=RSEED, n_jobs=-1
        ))
    ])

    gb = Pipeline(steps=[
        ("prep", preprocess),
        ("model", GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=3, subsample=0.9, random_state=RSEED
        ))
    ])

    def cv_summary(pipe, X, y, name=""):
        out = cross_validate(pipe, X, y, cv=cv, scoring=SCORERS, n_jobs=-1, return_train_score=False)
        r2  = out["test_r2"]
        rm  = -out["test_rmse"]
        ma  = -out["test_mae"]
        result = {
            "R2_mean": float(np.mean(r2)),   "R2_std": float(np.std(r2)),
            "RMSE_mean": float(np.mean(rm)), "RMSE_std": float(np.std(rm)),
            "MAE_mean": float(np.mean(ma)),  "MAE_std": float(np.std(ma)),
        }
        print(f"{name}: R² = {result['R2_mean']:.4f} ± {result['R2_std']:.4f}, RMSE = {result['RMSE_mean']:.4f} ± {result['RMSE_std']:.4f}")
        return result

    cv_rf = cv_summary(rf, X, y, "RF CV")
    cv_gb = cv_summary(gb, X, y, "GB CV")

    # Fit/validate
    rf.fit(X_train, y_train)
    gb.fit(X_train, y_train)
    pred_rf = rf.predict(X_valid)
    pred_gb = gb.predict(X_valid)

    def metrics(y_true, y_pred):
        return {
            "R2": float(r2_score(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
        }

    m_rf = metrics(y_valid, pred_rf)
    m_gb = metrics(y_valid, pred_gb)
    print(f"RF Valid: R² = {m_rf['R2']:.4f}, RMSE = {m_rf['RMSE']:.4f}, MAE = {m_rf['MAE']:.4f}")
    print(f"GB Valid: R² = {m_gb['R2']:.4f}, RMSE = {m_gb['RMSE']:.4f}, MAE = {m_gb['MAE']:.4f}")

    # ===== MODEL 2: NONLINEAR FEATURES (POLYNOMIAL) =====
    print("\n" + "="*60)
    print("MODEL 2: POLYNOMIAL FEATURES")
    print("="*60)

    X_poly = add_polynomial_features(X, num_cols, degree=2)
    X_train_poly, X_valid_poly, y_train_p, y_valid_p = train_test_split(X_poly, y, test_size=0.2, random_state=RSEED)

    poly_cols = [c for c in X_poly.columns if c not in X.columns]
    preprocess_poly = ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
            ("num", "passthrough", num_cols + poly_cols),
        ],
        remainder="drop"
    )

    gb_poly = Pipeline(steps=[
        ("prep", preprocess_poly),
        ("model", GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=3, subsample=0.9, random_state=RSEED
        ))
    ])

    cv_poly = cv_summary(gb_poly, X_poly, y, "GB Poly CV")
    gb_poly.fit(X_train_poly, y_train_p)
    pred_poly = gb_poly.predict(X_valid_poly)
    m_poly = metrics(y_valid_p, pred_poly)
    print(f"GB Poly Valid: R² = {m_poly['R2']:.4f}, RMSE = {m_poly['RMSE']:.4f}, MAE = {m_poly['MAE']:.4f}")

    # ===== MODEL 3: STEP FUNCTIONS =====
    print("\n" + "="*60)
    print("MODEL 3: STEP FUNCTIONS (QUANTILE-BASED)")
    print("="*60)

    X_step = add_step_functions(X, num_cols, n_quantiles=4)
    X_train_step, X_valid_step, y_train_s, y_valid_s = train_test_split(X_step, y, test_size=0.2, random_state=RSEED)

    step_cols = [c for c in X_step.columns if c not in X.columns]
    preprocess_step = ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
            ("num", "passthrough", num_cols + step_cols),
        ],
        remainder="drop"
    )

    gb_step = Pipeline(steps=[
        ("prep", preprocess_step),
        ("model", GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=3, subsample=0.9, random_state=RSEED
        ))
    ])

    cv_step = cv_summary(gb_step, X_step, y, "GB Step CV")
    gb_step.fit(X_train_step, y_train_s)
    pred_step = gb_step.predict(X_valid_step)
    m_step = metrics(y_valid_s, pred_step)
    print(f"GB Step Valid: R² = {m_step['R2']:.4f}, RMSE = {m_step['RMSE']:.4f}, MAE = {m_step['MAE']:.4f}")

    # ===== MODEL 4: SPLINE BASIS FUNCTIONS =====
    print("\n" + "="*60)
    print("MODEL 4: SPLINE BASIS FUNCTIONS")
    print("="*60)

    X_spline = add_spline_basis(X, num_cols, n_knots=3)
    X_train_spline, X_valid_spline, y_train_sp, y_valid_sp = train_test_split(X_spline, y, test_size=0.2, random_state=RSEED)

    spline_cols = [c for c in X_spline.columns if c not in X.columns]
    preprocess_spline = ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
            ("num", "passthrough", num_cols + spline_cols),
        ],
        remainder="drop"
    )

    gb_spline = Pipeline(steps=[
        ("prep", preprocess_spline),
        ("model", GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=3, subsample=0.9, random_state=RSEED
        ))
    ])

    cv_spline = cv_summary(gb_spline, X_spline, y, "GB Spline CV")
    gb_spline.fit(X_train_spline, y_train_sp)
    pred_spline = gb_spline.predict(X_valid_spline)
    m_spline = metrics(y_valid_sp, pred_spline)
    print(f"GB Spline Valid: R² = {m_spline['R2']:.4f}, RMSE = {m_spline['RMSE']:.4f}, MAE = {m_spline['MAE']:.4f}")

    # ===== MODEL 5: POLYNOMIAL + INTERACTIONS (GAM-like) =====
    print("\n" + "="*60)
    print("MODEL 5: POLYNOMIAL + INTERACTIONS (GAM-like)")
    print("="*60)

    X_gam = add_polynomial_features(X, num_cols, degree=2)
    X_gam = add_interactions(X_gam, num_cols)
    X_train_gam, X_valid_gam, y_train_g, y_valid_g = train_test_split(X_gam, y, test_size=0.2, random_state=RSEED)

    gam_cols = [c for c in X_gam.columns if c not in X.columns]
    preprocess_gam = ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
            ("num", "passthrough", num_cols + gam_cols),
        ],
        remainder="drop"
    )

    gb_gam = Pipeline(steps=[
        ("prep", preprocess_gam),
        ("model", GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=3, subsample=0.9, random_state=RSEED
        ))
    ])

    cv_gam = cv_summary(gb_gam, X_gam, y, "GB GAM-like CV")
    gb_gam.fit(X_train_gam, y_train_g)
    pred_gam = gb_gam.predict(X_valid_gam)
    m_gam = metrics(y_valid_g, pred_gam)
    print(f"GB GAM-like Valid: R² = {m_gam['R2']:.4f}, RMSE = {m_gam['RMSE']:.4f}, MAE = {m_gam['MAE']:.4f}")

    # ===== COMPARISON =====
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)

    models = {
        "Baseline RF": m_rf["R2"],
        "Baseline GB": m_gb["R2"],
        "Polynomial": m_poly["R2"],
        "Step Functions": m_step["R2"],
        "Spline Basis": m_spline["R2"],
        "GAM-like (Poly+Inter)": m_gam["R2"],
    }

    best_name = max(models, key=models.get)
    best_r2 = models[best_name]

    for name, r2 in sorted(models.items(), key=lambda x: x[1], reverse=True):
        print(f"{name:30s}: R² = {r2:.4f}")

    print(f"\n✓ BEST MODEL: {best_name} (R² = {best_r2:.4f})")

    # ===== DIAGNOSTICS (on best model) =====
    print("\n" + "="*60)
    print("DIAGNOSTICS (Baseline GB)")
    print("="*60)

    res_gb = y_valid - pred_gb
    if len(res_gb) <= 5000:
        sw_gb = stats.shapiro(res_gb)
        print(f"Shapiro-Wilk (Normality): p-value = {sw_gb.pvalue:.4f}")
    else:
        print("Shapiro-Wilk skipped (n > 5000)")

    # Breusch-Pagan
    def breusch_pagan_resid(pipe, X_df, resid):
        prep = pipe.named_steps["prep"]
        X_design = prep.transform(X_df)
        X_design = sm.add_constant(X_design, has_constant="add")
        lm = sm.OLS(resid, X_design).fit()
        bp = sms.het_breuschpagan(lm.resid, lm.model.exog)
        return {"LM_stat": float(bp[0]), "LM_pvalue": float(bp[1]), "F_stat": float(bp[2]), "F_pvalue": float(bp[3])}

    bp_gb = breusch_pagan_resid(gb, X_valid, res_gb)
    print(f"Breusch-Pagan (Homoscedasticity): F p-value = {bp_gb['F_pvalue']:.4f}")

    # ===== VISUALIZATIONS =====
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)

    out_dir = DOWNLOADS

    # Residual scatterplots
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.scatter(pred_gb, res_gb, s=10, alpha=0.6)
    plt.axhline(0, linestyle="--", color="red")
    plt.xlabel("GB Predicted")
    plt.ylabel("GB Residuals")
    plt.title("Residuals vs Fitted")

    plt.subplot(1, 2, 2)
    plt.hist(res_gb, bins=40, edgecolor="black")
    plt.xlabel("Residuals")
    plt.ylabel("Frequency")
    plt.title("Residuals Distribution")
    plt.tight_layout()
    plt.savefig(out_dir / "diagnostics_baseline.png", dpi=200)
    plt.close()

    # Model comparison barplot
    plt.figure(figsize=(10, 6))
    names = list(models.keys())
    scores = list(models.values())
    colors = ["green" if name == best_name else "steelblue" for name in names]
    plt.barh(names, scores, color=colors)
    plt.xlabel("Validation R²")
    plt.title("Model Comparison: Nonlinear Techniques")
    plt.xlim([min(scores) - 0.05, max(scores) + 0.05])
    for i, (name, score) in enumerate(models.items()):
        plt.text(score + 0.01, i, f"{score:.4f}", va="center")
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png", dpi=200)
    plt.close()

    print("✓ Saved: diagnostics_baseline.png, model_comparison.png")

    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)

if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()