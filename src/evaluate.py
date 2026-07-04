"""Held-out evaluation: discrimination, calibration, CPR backtest, S-curve,
SHAP driver attribution, and the -100bps rate-shock scenario.

All heavy computation lives here; :mod:`src.plots` only renders. Intermediate
results are cached to ``data/processed/eval.joblib`` so plotting is decoupled and
re-runnable, and headline numbers are appended to ``models/metrics.json``.
"""

from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd

from . import model as M


def _incentive_bins(cfg) -> np.ndarray:
    lo, hi, step = cfg.features.incentive_bins
    return np.arange(lo, hi + 1e-9, step)


def _load_artifacts(cfg):
    xgb = joblib.load(os.path.join(cfg.models_dir, "xgb_model.joblib"))
    calibrator = joblib.load(os.path.join(cfg.models_dir, "xgb_calibrator.joblib"))
    xpre = joblib.load(os.path.join(cfg.models_dir, "xgb_preprocessor.joblib"))
    meta = joblib.load(os.path.join(cfg.models_dir, "feature_meta.joblib"))
    test = pd.read_parquet(os.path.join(cfg.processed_dir, "test.parquet"))
    return xgb, calibrator, xpre, meta, test


# ---------------------------------------------------------------------------
# CPR cohort tracking
# ---------------------------------------------------------------------------
def _cohort_track(df: pd.DataFrame, group_col: str, min_n: int = 200) -> pd.DataFrame:
    """Realized vs predicted CPR per cohort (drops thin cohorts for stability)."""
    realized = M.cohort_cpr(df, group_col, "y").rename(columns={"cpr": "realized_cpr"})
    predicted = M.cohort_cpr(df, group_col, "smm_xgb").rename(columns={"cpr": "pred_cpr"})
    out = realized.merge(predicted[[group_col, "pred_cpr"]], on=group_col)
    out = out[out["n"] >= min_n].reset_index(drop=True)
    out["abs_err_cpr"] = (out["realized_cpr"] - out["pred_cpr"]).abs()
    return out


def _calibration(df: pd.DataFrame, n_bins: int) -> pd.DataFrame:
    """Reliability data: mean predicted SMM vs realized frequency per bin."""
    q = pd.qcut(df["smm_xgb"].rank(method="first"), n_bins, labels=False)
    g = df.groupby(q).agg(pred=("smm_xgb", "mean"), obs=("y", "mean"),
                          n=("y", "size")).reset_index(drop=True)
    return g


# ---------------------------------------------------------------------------
# Rate-shock scenario
# ---------------------------------------------------------------------------
def _predict_shocked(xgb, calibrator, xpre, meta, test: pd.DataFrame,
                     delta: float) -> np.ndarray:
    """Calibrated SMM after adding ``delta`` (%) to the refi incentive of every row."""
    shocked = test.copy()
    shocked["incentive"] = shocked["incentive"] + delta
    X = xpre.transform(shocked[meta["features"]])
    return calibrator.predict(xgb.predict_proba(X)[:, 1])


def _scurve(df: pd.DataFrame, bins: np.ndarray, smm_col: str) -> pd.DataFrame:
    """CPR (from mean SMM) as a function of binned incentive."""
    cut = pd.cut(df["incentive"], bins=bins)
    g = df.groupby(cut, observed=True)[smm_col].agg(["mean", "size"])
    g = g.rename(columns={"mean": "smm", "size": "n"})
    g["cpr"] = M.smm_to_cpr(g["smm"])
    g["mid"] = [iv.mid for iv in g.index]
    return g.reset_index(drop=True)


# ---------------------------------------------------------------------------
# SHAP + gain importance
# ---------------------------------------------------------------------------
def _importances(cfg, xgb, xpre, meta, test):
    names = meta["transformed_names"]

    # gain importance (per-feature average gain across splits)
    booster = xgb.get_booster()
    gain = booster.get_score(importance_type="gain")
    gain_series = pd.Series(
        {names[int(k[1:])]: v for k, v in gain.items() if k[1:].isdigit()}
    ).reindex(names).fillna(0.0).sort_values(ascending=False)

    # SHAP on a sample (keeps it fast)
    shap_info = None
    try:
        import shap
        n = min(cfg.evaluate.shap_sample, len(test))
        samp = test.sample(n=n, random_state=cfg.seed)
        Xs = xpre.transform(samp[meta["features"]])
        Xs = np.asarray(Xs.todense()) if hasattr(Xs, "todense") else np.asarray(Xs)
        explainer = shap.TreeExplainer(xgb)
        sv = explainer.shap_values(Xs)
        if isinstance(sv, list):  # older shap returns per-class list
            sv = sv[1]
        mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False)
        shap_info = {"values": sv, "X": Xs, "names": names, "mean_abs": mean_abs}
        print(f"[evaluate] SHAP computed on {n:,} rows; top driver: {mean_abs.index[0]}")
    except Exception as exc:  # SHAP optional / slow -> fall back to gain
        print(f"[evaluate] SHAP unavailable ({exc}); using gain importance only")

    return gain_series, shap_info


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def run_all(cfg) -> dict:
    from sklearn.metrics import brier_score_loss

    xgb, calibrator, xpre, meta, test = _load_artifacts(cfg)
    bins = _incentive_bins(cfg)
    print(f"[evaluate] held-out loan-months: {len(test):,}")

    # 1. discrimination already in metrics.json; recompute Brier for completeness
    brier = brier_score_loss(test["y"], test["smm_xgb"])

    # 2. calibration
    calib = _calibration(test, cfg.evaluate.calibration_bins)

    # 3. CPR backtest over time (out-of-sample)
    cpr_time = _cohort_track(test, "monthly_reporting_period")
    cpr_time_mae = float(cpr_time["abs_err_cpr"].mean())

    # 4. prepayment S-curve (realized vs predicted) + incentive-cohort CPR MAE
    scurve_real = _scurve(test, bins, "y").rename(columns={"cpr": "realized_cpr",
                                                           "smm": "realized_smm"})
    scurve_pred = _scurve(test, bins, "smm_xgb").rename(columns={"cpr": "pred_cpr",
                                                                 "smm": "pred_smm"})
    scurve = scurve_real.merge(scurve_pred[["mid", "pred_cpr", "pred_smm"]], on="mid")
    scurve_stable = scurve[scurve["n"] >= 200]
    cpr_incentive_mae = float(
        (scurve_stable["realized_cpr"] - scurve_stable["pred_cpr"]).abs().mean()
    )

    # 5. importances
    gain_series, shap_info = _importances(cfg, xgb, xpre, meta, test)

    # 6. rate-shock scenario: -rate_shock_bps/100 added to incentive
    shock_bps = cfg.scenario.rate_shock_bps
    delta = -shock_bps / 100.0
    base_cpr = float(M.smm_to_cpr(test["smm_xgb"].mean()))
    smm_shock = _predict_shocked(xgb, calibrator, xpre, meta, test, delta)
    shock_cpr = float(M.smm_to_cpr(smm_shock.mean()))
    delta_cpr = shock_cpr - base_cpr
    print(f"[evaluate] scenario {shock_bps}bps: base CPR={base_cpr:.2%} -> "
          f"shock CPR={shock_cpr:.2%}  (+{delta_cpr*100:.2f} CPR pts)")

    # shocked S-curve binned by BASE incentive (whole curve lifts) + GIF frames
    shocked_curve = test.copy()
    shocked_curve["smm_shock"] = smm_shock
    scurve_shock = _scurve(shocked_curve, bins, "smm_shock").rename(
        columns={"cpr": "shock_cpr"})
    scurve = scurve.merge(scurve_shock[["mid", "shock_cpr"]], on="mid")

    gif_frames = []
    max_bps = cfg.evaluate.gif_max_shock_bps
    for bps in np.linspace(0, max_bps, cfg.evaluate.gif_frames):
        d = -bps / 100.0
        smm_f = _predict_shocked(xgb, calibrator, xpre, meta, test, d)
        tmp = test.copy(); tmp["smm_f"] = smm_f
        curve = _scurve(tmp, bins, "smm_f")[["mid", "cpr", "n"]]
        overall = float(M.smm_to_cpr(smm_f.mean()))
        gif_frames.append({"bps": float(bps), "curve": curve, "overall_cpr": overall})

    # ---- persist eval bundle for plotting ---------------------------------
    eval_bundle = {
        "brier": brier, "calibration": calib, "cpr_time": cpr_time,
        "cpr_time_mae": cpr_time_mae, "scurve": scurve,
        "cpr_incentive_mae": cpr_incentive_mae,
        "gain_importance": gain_series, "shap": shap_info,
        "scenario": {"shock_bps": shock_bps, "base_cpr": base_cpr,
                     "shock_cpr": shock_cpr, "delta_cpr": delta_cpr},
        "gif_frames": gif_frames,
    }
    joblib.dump(eval_bundle, os.path.join(cfg.processed_dir, "eval.joblib"))

    # ---- headline metrics --------------------------------------------------
    top_feats = list(gain_series.head(8).index) if shap_info is None \
        else list(shap_info["mean_abs"].head(8).index)
    metrics = M.update_metrics(cfg, {
        "brier_xgb": float(brier),
        "cpr_mae_time_pts": round(cpr_time_mae * 100, 3),
        "cpr_mae_incentive_pts": round(cpr_incentive_mae * 100, 3),
        "scenario_shock_bps": shock_bps,
        "scenario_base_cpr": round(base_cpr, 4),
        "scenario_shock_cpr": round(shock_cpr, 4),
        "scenario_delta_cpr_pts": round(delta_cpr * 100, 3),
        "top_features": top_feats,
    })
    print(f"[evaluate] CPR MAE: time={cpr_time_mae*100:.2f} pts | "
          f"incentive={cpr_incentive_mae*100:.2f} pts")
    print(f"[evaluate] top drivers: {', '.join(top_feats[:5])}")
    return metrics
