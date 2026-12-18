#!/usr/bin/env python3
"""
train_paint_dml.py
==================
Phase 3 modelling script: Double/Debiased Machine Learning (DoubleML-IRM) for the
Indian decorative-paint supply chain.

Question answered
-----------------
What is the causal effect (in hours) of
  D1 = priority_dispatch_wave   (Priority / Same-Day Dispatch Wave)
  D2 = pre_tinted_ready_stock   (Pre-Tinted Ready-to-Ship Stock)
on Y = delivery_delay_hours, after adjusting for 11 market / product / seasonal /
inventory / credit / route confounders?

What gets saved (paint_dml_artifacts.pkl)
-----------------------------------------
 1. DML_IRM_ATE          debiased ATEs for D1 and D2 (+ naive diff, SE, CI, t, p, g0_R2, m0_AUC, overlap)
 2. policy               4-policy counterfactual outcome models (cross-fitted + full-data final models)
                         and doubly-robust population value of each policy
 3. cate_curves          CATE curves with 95% bands over route distance, order volume, stock cover
 4. segment_cate         CATE by city_tier / product_segment / season_regime (+ segment x season)
 5. policy_trees         shallow (depth 2 and 3) trees fitted on the orthogonal pseudo-outcomes psi

Method notes
------------
* Each binary treatment is estimated with DoubleMLIRM (score="ATE", 5-fold cross-fitting).
  The *other* treatment is included as a covariate, so each ATE is "holding the other lever's
  assignment pattern fixed".
* Nuisance learners: LightGBM if installed, else sklearn HistGradientBoosting.
* If `doubleml` is missing (or fails), a hand-rolled cross-fitted AIPW estimator with the same
  nuisance learners is used instead (identical estimand and score).
* psi (the Neyman-orthogonal pseudo-outcome / AIPW score) is
      psi_i = g1(X_i) - g0(X_i) + D_i (Y_i - g1(X_i)) / m(X_i) - (1 - D_i)(Y_i - g0(X_i)) / (1 - m(X_i))
  Its mean is the ATE; averages of psi over a subgroup are CATEs for that subgroup.

Usage
-----
    python train_paint_dml.py --data indian_paint_supply_chain_dml.csv --out paint_dml_artifacts.pkl
    python train_paint_dml.py --force-fallback      # skip doubleml + lightgbm (HistGradientBoosting AIPW)
"""
from __future__ import annotations

import argparse
import pickle
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

try:  # optional dependencies
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:  # pragma: no cover
    lgb = None
    HAS_LGBM = False
try:
    import doubleml as dml
    HAS_DML = True
except Exception:  # pragma: no cover
    dml = None
    HAS_DML = False

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
SEED = 2026
N_FOLDS = 5
CLIP = 0.01  # propensity trimming used inside the AIPW score (DoubleML default is also 0.01)

OUTCOME = "delivery_delay_hours"
TREATMENTS = {"D1": "priority_dispatch_wave", "D2": "pre_tinted_ready_stock"}
TREATMENT_LABELS = {"D1": "Priority / Same-Day Dispatch Wave", "D2": "Pre-Tinted Ready-to-Ship Stock"}

CAT_LEVELS = {
    "city_tier": ["Metro", "Tier_1", "Tier_2", "Tier_3_Rural"],
    "region_zone": ["North", "South", "East", "West", "Central"],
    "product_segment": ["Interior_Emulsion", "Exterior_WeatherCoat", "Economy_Distemper_Primer",
                        "Waterproofing_Specialty"],
    "season_regime": ["Normal_Offpeak", "Peak_Construction", "Monsoon_Slowdown", "Pre_Festive_Peak"],
}
CAT_COLS = list(CAT_LEVELS)
NUM_COLS = ["order_month", "day_of_week", "dealer_order_volume_l", "depot_stock_cover_days",
            "dealer_credit_days", "route_distance_km", "competitive_intensity_idx"]
CONFOUNDERS = CAT_COLS + NUM_COLS            # the 11 confounders
CATE_FEATURES = ["route_distance_km", "dealer_order_volume_l", "depot_stock_cover_days"]

# index = D1 + 2 * D2
POLICIES = [(0, 0), (1, 0), (0, 1), (1, 1)]
POLICY_LABELS = ["Standard (0,0)", "Priority dispatch (1,0)", "Pre-tinted stock (0,1)",
                 "Priority + pre-tinted (1,1)"]

CFG = {"use_lgbm": HAS_LGBM, "use_doubleml": HAS_DML}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# Learners
# --------------------------------------------------------------------------------------
def make_regressor(fast: bool = False):
    n_est, lr = (120, 0.08) if fast else (300, 0.04)
    if CFG["use_lgbm"]:
        return lgb.LGBMRegressor(n_estimators=n_est, learning_rate=lr, num_leaves=31, min_child_samples=40,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                                 random_state=SEED, n_jobs=-1, verbose=-1)
    return HistGradientBoostingRegressor(max_iter=n_est, learning_rate=lr, max_leaf_nodes=31,
                                         min_samples_leaf=40, l2_regularization=2.0,
                                         early_stopping=False, random_state=SEED)


def make_classifier(fast: bool = False):
    n_est, lr = (120, 0.08) if fast else (300, 0.04)
    if CFG["use_lgbm"]:
        return lgb.LGBMClassifier(n_estimators=n_est, learning_rate=lr, num_leaves=31, min_child_samples=40,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                                  random_state=SEED, n_jobs=-1, verbose=-1)
    return HistGradientBoostingClassifier(max_iter=n_est, learning_rate=lr, max_leaf_nodes=31,
                                          min_samples_leaf=40, l2_regularization=2.0,
                                          early_stopping=False, random_state=SEED)


def learner_name() -> str:
    return "LightGBM" if CFG["use_lgbm"] else "HistGradientBoosting"


# --------------------------------------------------------------------------------------
# Data + feature matrix
# --------------------------------------------------------------------------------------
def load_data(path: str | Path) -> pd.DataFrame:
    """Load and validate the CSV."""
    df = pd.read_csv(path)
    required = ["order_id", OUTCOME, *TREATMENTS.values(), *CONFOUNDERS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    n_missing = int(df[required].isna().sum().sum())
    if n_missing:
        warnings.warn(f"{n_missing} missing values found; imputing numerics with median, categoricals with mode.")
        for c in NUM_COLS + [OUTCOME]:
            df[c] = df[c].fillna(df[c].median())
        for c in CAT_COLS:
            df[c] = df[c].fillna(df[c].mode().iloc[0])
        df = df.dropna(subset=list(TREATMENTS.values()))

    for c in TREATMENTS.values():
        if not set(df[c].unique()) <= {0, 1}:
            raise ValueError(f"Treatment {c} must be binary 0/1.")
        df[c] = df[c].astype(int)
    for c in CAT_COLS:
        unknown = sorted(set(df[c].unique()) - set(CAT_LEVELS[c]))
        if unknown:
            raise ValueError(f"Unexpected levels in {c}: {unknown}. Expected {CAT_LEVELS[c]}")
    return df.reset_index(drop=True)


def feature_names() -> list[str]:
    return [f"{c}={lvl}" for c in CAT_COLS for lvl in CAT_LEVELS[c]] + list(NUM_COLS)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [("cat", OneHotEncoder(categories=[CAT_LEVELS[c] for c in CAT_COLS],
                               handle_unknown="ignore", sparse_output=False), CAT_COLS),
         ("num", "passthrough", NUM_COLS)],
        remainder="drop")


def design_matrix(df: pd.DataFrame, pre: ColumnTransformer | None = None):
    """Return (X, y, d1, d2, fitted_preprocessor). `order_id` is never used."""
    if pre is None:
        pre = build_preprocessor().fit(df[CONFOUNDERS])
    X = np.asarray(pre.transform(df[CONFOUNDERS]), dtype=np.float64)
    y = df[OUTCOME].to_numpy(dtype=np.float64)
    d1 = df[TREATMENTS["D1"]].to_numpy(dtype=int)
    d2 = df[TREATMENTS["D2"]].to_numpy(dtype=int)
    return X, y, d1, d2, pre


# --------------------------------------------------------------------------------------
# DoubleML-IRM (primary) and cross-fitted AIPW (fallback)
# --------------------------------------------------------------------------------------
def aipw_scores(y, d, g0, g1, m, clip: float = CLIP) -> np.ndarray:
    """Neyman-orthogonal pseudo-outcome psi (ATE score of the IRM model)."""
    mc = np.clip(m, clip, 1 - clip)
    return g1 - g0 + d * (y - g1) / mc - (1 - d) * (y - g0) / (1 - mc)


def _crossfit_nuisances(X, y, d, n_folds, seed, fast):
    """Own cross-fitting: g0 / g1 trained on controls / treated only, m on everything."""
    n = len(y)
    g0, g1, m = np.zeros(n), np.zeros(n), np.zeros(n)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, d):
        tr0, tr1 = tr[d[tr] == 0], tr[d[tr] == 1]
        g0[te] = make_regressor(fast).fit(X[tr0], y[tr0]).predict(X[te])
        g1[te] = make_regressor(fast).fit(X[tr1], y[tr1]).predict(X[te])
        m[te] = make_classifier(fast).fit(X[tr], d[tr]).predict_proba(X[te])[:, 1]
    return g0, g1, m


def _doubleml_irm(X, y, d, n_folds, seed, fast):
    """DoubleMLIRM with 5-fold cross-fitting; returns (theta, se, g0, g1, m)."""
    np.random.seed(seed)  # DoubleML draws its sample splits from NumPy's global RNG
    data = dml.DoubleMLData.from_arrays(X, y, d)
    obj = dml.DoubleMLIRM(data, ml_g=make_regressor(fast), ml_m=make_classifier(fast),
                          n_folds=n_folds, n_rep=1, score="ATE", trimming_threshold=CLIP)
    obj.fit(store_predictions=True)
    preds = obj.predictions
    g0 = np.asarray(preds["ml_g0"])[:, 0, 0]
    g1 = np.asarray(preds["ml_g1"])[:, 0, 0]
    m = np.asarray(preds["ml_m"])[:, 0, 0]
    if not (np.isfinite(g0).all() and np.isfinite(g1).all() and np.isfinite(m).all()):
        raise RuntimeError("DoubleML returned non-finite nuisance predictions")
    return float(obj.coef[0]), float(obj.se[0]), g0, g1, m


def estimate_irm(X, y, d, n_folds: int = N_FOLDS, seed: int = SEED, fast: bool = False,
                 prefer_doubleml: bool = True) -> dict:
    """Cross-fitted IRM estimate of the ATE of binary `d` on `y`, adjusting for X."""
    engine = None
    theta = se = None
    if prefer_doubleml and CFG["use_doubleml"]:
        try:
            theta, se, g0, g1, m = _doubleml_irm(X, y, d, n_folds, seed, fast)
            engine = f"DoubleMLIRM + {learner_name()}"
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"DoubleMLIRM failed ({exc!r}); falling back to cross-fitted AIPW.")
    if engine is None:
        g0, g1, m = _crossfit_nuisances(X, y, d, n_folds, seed, fast)
        engine = f"Cross-fitted AIPW + {learner_name()}"
    psi = aipw_scores(y, d, g0, g1, m)
    if theta is None:
        theta = float(psi.mean())
        se = float(psi.std(ddof=1) / np.sqrt(len(psi)))
    return {"theta": theta, "se": se, "psi": psi, "g0": g0, "g1": g1, "m": m, "engine": engine}


def summarise_effect(key: str, y, d, est: dict) -> dict:
    theta, se = est["theta"], est["se"]
    t = theta / se if se > 0 else np.nan
    p = 2 * (1 - stats.norm.cdf(abs(t)))
    m = est["m"]
    return {
        "Treatment": key,
        "Treatment_Col": TREATMENTS[key],
        "Label": TREATMENT_LABELS[key],
        "Naive_Diff_Hrs": float(y[d == 1].mean() - y[d == 0].mean()),
        "DML_IRM_ATE_Hrs": theta,
        "Std_Error": se,
        "CI_95_Low": theta - 1.96 * se,
        "CI_95_High": theta + 1.96 * se,
        "t_stat": t,
        "p_value": p,
        "g0_R2": float(r2_score(y[d == 0], est["g0"][d == 0])),
        "g1_R2": float(r2_score(y[d == 1], est["g1"][d == 1])),
        "m0_AUC": float(roc_auc_score(d, m)),
        "Extreme_Propensity_Pct": float(((m < 0.02) | (m > 0.98)).mean() * 100),
        "N_Treated": int(d.sum()),
        "N_Control": int((1 - d).sum()),
        "Engine": est["engine"],
    }


# --------------------------------------------------------------------------------------
# Joint 4-policy counterfactual models
# --------------------------------------------------------------------------------------
def joint_policy_models(X, y, d1, d2, n_folds: int = N_FOLDS, seed: int = SEED) -> dict:
    """
    Cross-fitted outcome models mu_k(x) = E[Y | X=x, (D1,D2)=policy k] for all four policies, plus a
    4-class propensity model for doubly-robust population values. Final models (fit on all rows of each
    policy cell) are stored so the dashboard can predict exact counterfactuals for a new order.
    """
    n = len(y)
    cell = d1 + 2 * d2
    counts = np.bincount(cell, minlength=4)
    if (counts < 50).any():
        warnings.warn(f"Some policy cells have very few observations: {counts.tolist()}")

    mu = np.zeros((n, 4))
    e = np.zeros((n, 4))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, cell):
        for k in range(4):
            trk = tr[cell[tr] == k]
            mu[te, k] = make_regressor().fit(X[trk], y[trk]).predict(X[te])
        clf = make_classifier().fit(X[tr], cell[tr])
        proba = np.zeros((len(te), 4))
        proba[:, clf.classes_.astype(int)] = clf.predict_proba(X[te])
        e[te] = proba
    e = np.clip(e, CLIP, 1.0)

    # Doubly-robust value (mean delay) of each policy applied to the whole population
    rows = []
    psi_k = np.zeros((n, 4))
    for k in range(4):
        psi_k[:, k] = mu[:, k] + (cell == k) * (y - mu[:, k]) / e[:, k]
    for k, (a, b) in enumerate(POLICIES):
        v = psi_k[:, k].mean()
        se = psi_k[:, k].std(ddof=1) / np.sqrt(n)
        contrast = psi_k[:, k] - psi_k[:, 0]
        cm, cs = contrast.mean(), contrast.std(ddof=1) / np.sqrt(n)
        rows.append({
            "Policy": POLICY_LABELS[k], "D1": a, "D2": b, "N_Observed": int(counts[k]),
            "Naive_Mean_Delay_Hrs": float(y[cell == k].mean()) if counts[k] else np.nan,
            "DR_Mean_Delay_Hrs": float(v), "Std_Error": float(se),
            "CI_95_Low": float(v - 1.96 * se), "CI_95_High": float(v + 1.96 * se),
            "Effect_vs_Standard_Hrs": float(cm), "Effect_SE": float(cs),
            "Effect_CI_Low": float(cm - 1.96 * cs), "Effect_CI_High": float(cm + 1.96 * cs),
            "Mean_Propensity": float(e[:, k].mean()),
            "Extreme_Propensity_Pct": float(((e[:, k] < 0.02)).mean() * 100),
        })
    value_table = pd.DataFrame(rows)

    best = mu.argmin(axis=1)
    opt_share = pd.DataFrame({"Policy": POLICY_LABELS,
                              "Share_Orders_Pct": np.bincount(best, minlength=4) / n * 100})
    oof_rmse = [float(np.sqrt(np.mean((y[cell == k] - mu[cell == k, k]) ** 2))) for k in range(4)]

    log("  fitting final 4-policy outcome models on all data ...")
    final_models = [make_regressor().fit(X[cell == k], y[cell == k]) for k in range(4)]

    return {"policies": POLICIES, "labels": POLICY_LABELS, "final_models": final_models,
            "oof_mu": mu.astype(np.float32), "oof_rmse": oof_rmse, "value_table": value_table,
            "optimal_share": opt_share, "cell_counts": counts.tolist()}


# --------------------------------------------------------------------------------------
# CATE heterogeneity
# --------------------------------------------------------------------------------------
def kernel_cate_curve(x: np.ndarray, psi: np.ndarray, grid_n: int = 60) -> pd.DataFrame:
    """Gaussian-kernel local average of psi over x with a 95% band (local-variance SE)."""
    lo, hi = np.percentile(x, [2, 98])
    grid = np.linspace(lo, hi, grid_n)
    h = max((np.percentile(x, 95) - np.percentile(x, 5)) * 0.07, 1e-9)
    W = np.exp(-0.5 * ((grid[:, None] - x[None, :]) / h) ** 2)
    sw = W.sum(axis=1)
    mean = (W @ psi) / sw
    resid = psi[None, :] - mean[:, None]
    se = np.sqrt((W ** 2 * resid ** 2).sum(axis=1)) / sw
    return pd.DataFrame({"x": grid, "cate": mean, "ci_low": mean - 1.96 * se, "ci_high": mean + 1.96 * se})


def binned_cate_curve(x: np.ndarray, psi: np.ndarray, n_bins: int = 20) -> pd.DataFrame:
    bins = pd.qcut(pd.Series(x), q=n_bins, duplicates="drop")
    g = pd.DataFrame({"x": x, "psi": psi, "bin": bins}).groupby("bin", observed=True)
    out = g.agg(x=("x", "mean"), cate=("psi", "mean"), sd=("psi", "std"), n=("psi", "size")).reset_index(drop=True)
    se = out["sd"] / np.sqrt(out["n"])
    out["ci_low"], out["ci_high"] = out["cate"] - 1.96 * se, out["cate"] + 1.96 * se
    return out.drop(columns="sd")


def group_cate(df: pd.DataFrame, psi: np.ndarray, by: list[str]) -> pd.DataFrame:
    tmp = df[by].copy()
    tmp["psi"] = psi
    g = tmp.groupby(by, observed=True)["psi"].agg(["mean", "std", "size"]).reset_index()
    g.columns = [*by, "cate", "sd", "n"]
    g["se"] = g["sd"] / np.sqrt(g["n"])
    g["ci_low"], g["ci_high"] = g["cate"] - 1.96 * g["se"], g["cate"] + 1.96 * g["se"]
    return g.drop(columns="sd")


# --------------------------------------------------------------------------------------
# Shallow policy trees on psi
# --------------------------------------------------------------------------------------
def _fmt_num(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.1f}"


def _simplify(raw: list[tuple[str, bool, float]]) -> list[str]:
    """Merge the split path into one readable condition per feature."""
    order: list[str] = []
    num: dict[str, list] = {}
    cat_eq: dict[str, str] = {}
    cat_ne: dict[str, list] = {}
    for name, is_left, thr in raw:
        if "=" in name:                      # one-hot column: value <= 0.5 means "not this level"
            col, lvl = name.split("=", 1)
            if col not in order:
                order.append(col)
            if is_left:
                cat_ne.setdefault(col, []).append(lvl)
            else:
                cat_eq[col] = lvl
        else:
            if name not in order:
                order.append(name)
            lo_hi = num.setdefault(name, [None, None])        # [lower bound (>), upper bound (<=)]
            if is_left:
                lo_hi[1] = thr if lo_hi[1] is None else min(lo_hi[1], thr)
            else:
                lo_hi[0] = thr if lo_hi[0] is None else max(lo_hi[0], thr)
    out = []
    for key in order:
        if key in cat_eq:
            out.append(f"{key} = {cat_eq[key]}")
        elif key in cat_ne:
            out.append(f"{key} \u2260 " + ", ".join(cat_ne[key]) if len(cat_ne[key]) == 1
                       else f"{key} not in {{{', '.join(cat_ne[key])}}}")
        else:
            lo, hi = num[key]
            if lo is not None and hi is not None:
                out.append(f"{_fmt_num(lo)} < {key} \u2264 {_fmt_num(hi)}")
            elif lo is not None:
                out.append(f"{key} > {_fmt_num(lo)}")
            else:
                out.append(f"{key} \u2264 {_fmt_num(hi)}")
    return out


def _leaf_paths(tree: DecisionTreeRegressor, names: list[str]) -> dict[int, list[str]]:
    t = tree.tree_
    paths: dict[int, list[str]] = {}

    def rec(node: int, raw: list) -> None:
        if t.children_left[node] == -1:
            paths[node] = _simplify(raw)
            return
        f, thr = names[t.feature[node]], float(t.threshold[node])
        rec(t.children_left[node], raw + [(f, True, thr)])
        rec(t.children_right[node], raw + [(f, False, thr)])

    rec(0, [])
    return paths


def fit_policy_tree(Xm: np.ndarray, psi: np.ndarray, names: list[str], depth: int,
                    seed: int = SEED) -> dict:
    """Depth-limited regression tree on psi. Leaf mean = CATE; negative CATE => lever reduces delay."""
    n = len(psi)
    min_leaf = max(300, int(0.01 * n))
    tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf, random_state=seed).fit(Xm, psi)
    leaf_id = tree.apply(Xm)
    paths = _leaf_paths(tree, names)
    rules = []
    for node, conds in paths.items():
        v = psi[leaf_id == node]
        mean, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
        apply_it = mean < 0
        rules.append({
            "Conditions": conds or ["All orders"],
            "Rule_Text": " AND ".join(conds) if conds else "All orders",
            "N": int(len(v)), "Share_Pct": float(len(v) / n * 100),
            "CATE_Hrs": mean, "SE": se, "CI_Low": mean - 1.96 * se, "CI_High": mean + 1.96 * se,
            "Significant": bool((mean - 1.96 * se > 0) or (mean + 1.96 * se < 0)),
            "Action": "Apply" if apply_it else "Do not apply",
            "Expected_Reduction_Hrs": float(-mean) if apply_it else 0.0,
        })
    rules.sort(key=lambda r: r["CATE_Hrs"])

    # Honest (2-fold sample-split) value of the rule: avg hours saved per order vs never applying
    rng = np.random.default_rng(seed)
    halves = np.array_split(rng.permutation(n), 2)
    gains = []
    for a, b in [(0, 1), (1, 0)]:
        t2 = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf, random_state=seed)
        t2.fit(Xm[halves[a]], psi[halves[a]])
        treat = t2.predict(Xm[halves[b]]) < 0
        gains.append(float(-(psi[halves[b]] * treat).mean()))
    in_sample = float(sum(r["Expected_Reduction_Hrs"] * r["N"] for r in rules) / n)
    summary = {"depth": depth, "n_leaves": len(rules), "min_leaf": min_leaf,
               "policy_gain_in_sample_hrs": in_sample, "policy_gain_honest_hrs": float(np.mean(gains)),
               "treat_all_gain_hrs": float(-psi.mean()),
               "share_treated_pct": float(sum(r["Share_Pct"] for r in rules if r["Action"] == "Apply"))}
    return {"rules": rules, "summary": summary}


# --------------------------------------------------------------------------------------
# Random-confounder (placebo) refutation, reused live by the dashboard
# --------------------------------------------------------------------------------------
def placebo_refutation(df: pd.DataFrame, pre: ColumnTransformer, treatment_key: str, n_sub: int,
                       n_folds: int = 3, seed: int = SEED, n_placebo: int = 1, fast: bool = True,
                       prefer_doubleml: bool = True) -> dict:
    """
    Append pure-noise column(s) `Random_Placebo_X` to the confounder matrix, re-estimate the IRM ATE on a
    random subsample and compare with the same subsample WITHOUT the noise column.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=min(int(n_sub), len(df)), replace=False)
    sub = df.iloc[idx].reset_index(drop=True)
    X, y, d1, d2, _ = design_matrix(sub, pre)
    d, other = (d1, d2) if treatment_key == "D1" else (d2, d1)
    Xc = np.column_stack([X, other])
    base = estimate_irm(Xc, y, d, n_folds, seed, fast, prefer_doubleml)
    noise = rng.standard_normal((len(sub), n_placebo))
    pert = estimate_irm(np.column_stack([Xc, noise]), y, d, n_folds, seed, fast, prefer_doubleml)
    return {
        "treatment": treatment_key, "n": int(len(sub)), "n_folds": n_folds, "seed": seed,
        "n_placebo": n_placebo, "engine": base["engine"],
        "baseline_ate": base["theta"], "baseline_se": base["se"],
        "perturbed_ate": pert["theta"], "perturbed_se": pert["se"],
        "delta": pert["theta"] - base["theta"],
    }


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="indian_paint_supply_chain_dml.csv")
    ap.add_argument("--out", default="paint_dml_artifacts.pkl")
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--force-fallback", action="store_true",
                    help="Ignore doubleml and lightgbm; use cross-fitted AIPW with HistGradientBoosting.")
    args = ap.parse_args(argv)

    if args.force_fallback:
        CFG["use_doubleml"], CFG["use_lgbm"] = False, False
    np.random.seed(SEED)
    t0 = time.time()

    log(f"Engine: {'DoubleMLIRM' if CFG['use_doubleml'] else 'cross-fitted AIPW'} | learners: {learner_name()} "
        f"| folds: {args.folds} | SEED={SEED}")
    df = load_data(args.data)
    log(f"Loaded {len(df):,} rows from {args.data}")
    X, y, d1, d2, pre = design_matrix(df)
    names = feature_names()
    assert X.shape[1] == len(names)

    # 1) Debiased ATEs ----------------------------------------------------------------
    estimates, psis = {}, {}
    for key, d, other in (("D1", d1, d2), ("D2", d2, d1)):
        log(f"Estimating DML-IRM for {key} ({TREATMENTS[key]}) ...")
        est = estimate_irm(np.column_stack([X, other]), y, d, args.folds, SEED)
        estimates[key] = summarise_effect(key, y, d, est)
        psis[key] = est["psi"]
    ate_df = pd.DataFrame(estimates.values())
    log("Debiased effects:\n" + ate_df[["Treatment", "Naive_Diff_Hrs", "DML_IRM_ATE_Hrs", "Std_Error", "CI_95_Low",
                                       "CI_95_High", "p_value", "g0_R2", "m0_AUC",
                                       "Extreme_Propensity_Pct"]].round(3).to_string(index=False))

    # 2) Joint 4-policy models ----------------------------------------------------------
    log("Fitting joint 4-policy counterfactual models ...")
    policy = joint_policy_models(X, y, d1, d2, args.folds)
    log("Policy values (doubly robust):\n" + policy["value_table"][
        ["Policy", "N_Observed", "DR_Mean_Delay_Hrs", "Effect_vs_Standard_Hrs"]].round(2).to_string(index=False))

    # 3) CATE curves + segments ---------------------------------------------------------
    log("Computing CATE curves and segment breakdowns ...")
    cate_curves, segment_cate = {}, {}
    for key in ("D1", "D2"):
        cate_curves[key] = {f: {"smooth": kernel_cate_curve(df[f].to_numpy(float), psis[key]),
                                "bins": binned_cate_curve(df[f].to_numpy(float), psis[key])}
                            for f in CATE_FEATURES}
        segment_cate[key] = {
            "single": pd.concat([group_cate(df, psis[key], [c]).rename(columns={c: "level"}).assign(dimension=c)
                                 for c in ("city_tier", "product_segment", "season_regime")], ignore_index=True),
            "cross": group_cate(df, psis[key], ["product_segment", "season_regime"]),
            "tier_by_segment": group_cate(df, psis[key], ["city_tier", "product_segment"]),
        }

    # 4) Policy trees ------------------------------------------------------------------------
    log("Fitting policy trees on orthogonal pseudo-outcomes ...")
    Xm = X  # confounders only
    policy_trees = {key: {depth: fit_policy_tree(Xm, psis[key], names, depth) for depth in (2, 3)}
                    for key in ("D1", "D2")}
    for key in ("D1", "D2"):
        s = policy_trees[key][3]["summary"]
        log(f"  {key} depth-3 tree: {s['n_leaves']} leaves, honest gain {s['policy_gain_honest_hrs']:.2f} h/order "
            f"(treat-all {s['treat_all_gain_hrs']:.2f} h)")

    # Metadata for the dashboard ----------------------------------------------------------------
    num_meta = {}
    for c in NUM_COLS:
        s = df[c]
        num_meta[c] = {"min": float(s.min()), "max": float(s.max()), "median": float(s.median()),
                       "p5": float(s.quantile(0.05)), "p95": float(s.quantile(0.95)),
                       "is_int": bool(np.allclose(s, np.round(s)))}
    y_q = {f"p{q}": float(np.percentile(y, q)) for q in (5, 25, 50, 60, 75, 95)}
    meta = {"seed": SEED, "n_rows": int(len(df)), "n_folds": args.folds, "engine": estimates["D1"]["Engine"],
            "learner": learner_name(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "n_confounders": len(CONFOUNDERS),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                         "doubleml": getattr(dml, "__version__", None), "lightgbm": getattr(lgb, "__version__", None)},
            "outcome_quantiles": y_q, "num_meta": num_meta, "cat_levels": CAT_LEVELS,
            "feature_names": names, "data_path": str(args.data)}

    artifacts = {"meta": meta, "preprocessor": pre, "DML_IRM_ATE": ate_df, "policy": policy,
                 "cate_curves": cate_curves, "segment_cate": segment_cate, "policy_trees": policy_trees,
                 "psi": {k: v.astype(np.float32) for k, v in psis.items()}}
    with open(args.out, "wb") as fh:
        pickle.dump(artifacts, fh, protocol=pickle.HIGHEST_PROTOCOL)
    log(f"Saved {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
