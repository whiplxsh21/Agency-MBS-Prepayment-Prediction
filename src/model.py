"""Discrete-time hazard models: logistic baseline + XGBoost.

The models predict ``P(prepay in month t | survived to t)`` — the single-month
mortality (SMM) for each loan-month. SMM aggregates to the annualized CPR via
``CPR = 1 - (1 - SMM)^12``.
"""

from __future__ import annotations

import json
import os

import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

from . import features as F

# ---------------------------------------------------------------------------
# SMM <-> CPR
# ---------------------------------------------------------------------------
def smm_to_cpr(smm):
    """Annualized CPR from single-month mortality: CPR = 1 - (1 - SMM)^12."""
    smm = np.clip(np.asarray(smm, dtype=float), 0.0, 0.9999)
    return 1.0 - (1.0 - smm) ** 12


def cohort_cpr(df: pd.DataFrame, group_cols, smm_col: str) -> pd.DataFrame:
    """Aggregate loan-month SMM within cohorts and convert to CPR.

    Returns one row per cohort with mean SMM, CPR, and loan-month count. Averaging
    SMM then annualising is the standard pool-level CPR convention.
    """
    g = df.groupby(group_cols, observed=True)[smm_col].agg(["mean", "size"])
    g = g.rename(columns={"mean": "smm", "size": "n"})
    g["cpr"] = smm_to_cpr(g["smm"])
    return g.reset_index()


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------
def make_split(df: pd.DataFrame, cfg) -> dict:
    """Return boolean masks + metadata for train/test per the configured scheme.

    Primary scheme is 'vintage' (train earlier origination years, hold out the
    latest). Falls back to a time-based split on the reporting month when only a
    single vintage is available or scheme == 'time'.
    """
    vints = sorted(int(v) for v in df["vintage"].unique())
    scheme = cfg.split.scheme

    if scheme == "vintage" and len(vints) > 1:
        holdout = cfg.split.holdout_vintages
        if any(str(h).lower() == "latest" for h in holdout):
            test_vints = {max(vints)}
        else:
            test_vints = {int(h) for h in holdout}
        test_mask = df["vintage"].isin(test_vints).to_numpy()
        meta = {"scheme": "vintage", "train_vintages": sorted(set(vints) - test_vints),
                "test_vintages": sorted(test_vints)}
    else:
        if scheme == "vintage":
            print("[model] only one vintage present -> falling back to time split")
        cut = df["monthly_reporting_period"].quantile(1.0 - cfg.split.time_holdout_frac)
        test_mask = (df["monthly_reporting_period"] > cut).to_numpy()
        meta = {"scheme": "time", "time_cutoff_ym": int(cut),
                "test_frac": cfg.split.time_holdout_frac}

    train_mask = ~test_mask
    meta.update(n_train=int(train_mask.sum()), n_test=int(test_mask.sum()))
    return {"train": train_mask, "test": test_mask, "meta": meta}


def _val_slice(train_df: pd.DataFrame, cfg) -> np.ndarray:
    """Carve the latest ``val_frac`` of the training months as a validation set."""
    cut = train_df["monthly_reporting_period"].quantile(1.0 - cfg.split.val_frac)
    return (train_df["monthly_reporting_period"] > cut).to_numpy()


# ---------------------------------------------------------------------------
# Preprocessors
# ---------------------------------------------------------------------------
def _logistic_preprocessor() -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore",
                                             min_frequency=50, sparse_output=True))])
    return ColumnTransformer([("num", num, F.NUMERIC_FEATURES),
                              ("cat", cat, F.CATEGORICAL_FEATURES)])


def _xgb_preprocessor() -> ColumnTransformer:
    # XGBoost handles NaN natively, so numerics pass through untouched. Categoricals
    # are ordinal-encoded with unseen categories mapped to -1.
    cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                         encoded_missing_value=-1)
    return ColumnTransformer([("num", "passthrough", F.NUMERIC_FEATURES),
                              ("cat", cat, F.CATEGORICAL_FEATURES)])


# ---------------------------------------------------------------------------
# metrics.json helpers (stages update it incrementally)
# ---------------------------------------------------------------------------
def metrics_path(cfg) -> str:
    return os.path.join(cfg.models_dir, "metrics.json")


def load_metrics(cfg) -> dict:
    p = metrics_path(cfg)
    if os.path.exists(p):
        with open(p) as fh:
            return json.load(fh)
    return {}


def update_metrics(cfg, new: dict) -> dict:
    m = load_metrics(cfg)
    m.update(new)
    with open(metrics_path(cfg), "w") as fh:
        json.dump(m, fh, indent=2, default=_json_default)
    return m


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
def train(cfg, feat: pd.DataFrame | None = None, force: bool = False) -> dict:
    """Train both models on the train split, evaluate discrimination on the
    held-out test split, persist artifacts, and write headline metrics."""
    xgb_path = os.path.join(cfg.models_dir, "xgb_model.joblib")
    if os.path.exists(xgb_path) and not force and feat is None:
        print("[model] artifacts already present; use force=True to retrain.")
        return load_metrics(cfg)

    if feat is None:
        feat = pd.read_parquet(os.path.join(cfg.processed_dir, "features.parquet"))

    split = make_split(feat, cfg)
    train_df = feat.loc[split["train"]].reset_index(drop=True)
    test_df = feat.loc[split["test"]].reset_index(drop=True)
    if len(train_df) == 0 or len(test_df) == 0:
        raise ValueError(f"Empty train/test split: {split['meta']}. "
                         "Check split.scheme / holdout_vintages in config.yaml.")
    print(f"[model] split ({split['meta']['scheme']}): "
          f"train={len(train_df):,}  test={len(test_df):,}")

    X_cols = F.FEATURES
    y_tr = train_df[F.TARGET].to_numpy()
    y_te = test_df[F.TARGET].to_numpy()

    # ---- validation slice for XGBoost early stopping -----------------------
    val_mask = _val_slice(train_df, cfg)
    fit_mask = ~val_mask
    pos = max(int(y_tr[fit_mask].sum()), 1)
    neg = int((y_tr[fit_mask] == 0).sum())
    spw = neg / pos
    print(f"[model] class balance (fit): pos={pos:,} neg={neg:,} "
          f"scale_pos_weight={spw:.1f}")

    # ---- Logistic baseline -------------------------------------------------
    print("[model] training logistic hazard baseline ...")
    logit = Pipeline([
        ("prep", _logistic_preprocessor()),
        ("clf", LogisticRegression(class_weight="balanced",
                                   max_iter=cfg.model.logistic.max_iter,
                                   C=cfg.model.logistic.C, n_jobs=-1)),
    ])
    with warnings.catch_warnings():
        # harmless "…encountered in matmul" RuntimeWarnings from the Accelerate
        # BLAS on Apple silicon during lbfgs; the fit itself is valid.
        warnings.filterwarnings("ignore", message=".*matmul.*",
                                category=RuntimeWarning)
        logit.fit(train_df[X_cols], y_tr)
    smm_logit = logit.predict_proba(test_df[X_cols])[:, 1]

    # ---- XGBoost main model ------------------------------------------------
    print("[model] training XGBoost hazard model ...")
    xpre = _xgb_preprocessor()
    Xtr = xpre.fit_transform(train_df[X_cols])
    Xte = xpre.transform(test_df[X_cols])
    xp = cfg.model.xgboost
    xgb = XGBClassifier(
        n_estimators=xp.n_estimators, max_depth=xp.max_depth,
        learning_rate=xp.learning_rate, subsample=xp.subsample,
        colsample_bytree=xp.colsample_bytree,
        early_stopping_rounds=xp.early_stopping_rounds,
        objective="binary:logistic", eval_metric="auc",
        scale_pos_weight=spw, tree_method="hist",
        random_state=cfg.seed, n_jobs=-1,
    )
    xgb.fit(Xtr[fit_mask], y_tr[fit_mask],
            eval_set=[(Xtr[val_mask], y_tr[val_mask])], verbose=False)
    best_it = getattr(xgb, "best_iteration", None)
    print(f"[model] XGBoost best_iteration={best_it} of {xp.n_estimators}")

    # ---- probability calibration (critical for CPR) ------------------------
    # scale_pos_weight sharpens ranking but inflates probabilities away from the
    # true prepay rate. Since predicted SMM must aggregate to CPR, we isotonic-
    # calibrate raw XGBoost probabilities on the (held-back) validation slice so
    # predicted SMM is a genuine probability. Isotonic is monotonic, so AUC is
    # unchanged; log-loss/Brier and cohort-CPR accuracy improve sharply.
    raw_val = xgb.predict_proba(Xtr[val_mask])[:, 1]
    raw_test = xgb.predict_proba(Xte)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(raw_val, y_tr[val_mask])
    smm_xgb = calibrator.predict(raw_test)
    print(f"[model] calibrated mean SMM: pred={smm_xgb.mean():.4%} "
          f"vs realized={y_te.mean():.4%}")

    # ---- discrimination on held-out set ------------------------------------
    # AUC is rank-based -> measured on the model's native (raw) scores; isotonic
    # calibration only introduces ties. Probability-quality metrics (log-loss,
    # Brier) use the calibrated SMM that actually feeds CPR.
    auc_logit = roc_auc_score(y_te, smm_logit)
    auc_xgb = roc_auc_score(y_te, raw_test)
    ll_logit = log_loss(y_te, smm_logit, labels=[0, 1])
    ll_xgb = log_loss(y_te, smm_xgb, labels=[0, 1])
    brier_xgb = brier_score_loss(y_te, smm_xgb)
    print(f"[model] AUC   logistic={auc_logit:.4f}  xgb={auc_xgb:.4f}")
    print(f"[model] logloss logistic={ll_logit:.4f}  xgb={ll_xgb:.4f}  "
          f"brier(xgb)={brier_xgb:.4f}")

    # ---- transformed feature names (for gain importance / SHAP) ------------
    feat_names = list(xpre.get_feature_names_out())
    feat_names = [n.split("__", 1)[-1] for n in feat_names]  # strip transformer prefix

    # ---- persist artifacts -------------------------------------------------
    joblib.dump(logit, os.path.join(cfg.models_dir, "logistic_model.joblib"))
    joblib.dump(xgb, xgb_path)
    joblib.dump(calibrator, os.path.join(cfg.models_dir, "xgb_calibrator.joblib"))
    joblib.dump(xpre, os.path.join(cfg.models_dir, "xgb_preprocessor.joblib"))
    joblib.dump({"features": F.FEATURES, "numeric": F.NUMERIC_FEATURES,
                 "categorical": F.CATEGORICAL_FEATURES,
                 "transformed_names": feat_names},
                os.path.join(cfg.models_dir, "feature_meta.joblib"))

    # test frame with predictions -> reused by evaluate/plots
    keep = list(dict.fromkeys(
        X_cols + [F.TARGET, "monthly_reporting_period", "rpt_year", "rpt_month",
                  "vintage", "orig_interest_rate", "pmms_rate"]))
    keep = [c for c in keep if c in test_df.columns]
    test_out = test_df[keep].copy()
    test_out["smm_xgb"] = smm_xgb
    test_out["smm_logit"] = smm_logit
    test_out.to_parquet(os.path.join(cfg.processed_dir, "test.parquet"), index=False)

    metrics = update_metrics(cfg, {
        "n_loans": int(feat["loan_seq_num"].nunique()),
        "n_loan_months": int(len(feat)),
        "n_loan_months_test": int(len(test_df)),
        "n_prepay_events": int(feat[F.TARGET].sum()),
        "monthly_prepay_rate": float(feat[F.TARGET].mean()),
        "split": split["meta"],
        "auc_logistic": float(auc_logit),
        "auc_xgb": float(auc_xgb),
        "logloss_logistic": float(ll_logit),
        "logloss_xgb": float(ll_xgb),
        "brier_xgb": float(brier_xgb),
        "xgb_best_iteration": int(best_it) if best_it is not None else None,
    })
    print(f"[model] wrote artifacts + metrics -> {cfg.models_dir}")
    return metrics
