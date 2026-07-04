#!/usr/bin/env python
"""End-to-end orchestrator for the Agency MBS prepayment model.

Runs the full pipeline in order on whatever data sits in ``data/raw/``:

    1. build the loan-month hazard panel         -> data/processed/panel.parquet
    2. engineer features                         -> data/processed/features.parquet
    3. train logistic + XGBoost hazard models    -> models/*.joblib + metrics.json
    4. evaluate: CPR backtest, S-curve, SHAP,
       -100bps rate-shock scenario               -> updates metrics.json
    5. render all figures + animated GIF         -> figures/*.png, *.gif
    6. regenerate the finance-first README        -> README.md  (real numbers only)

Usage:
    python run.py                # run everything, using cached stages if present
    python run.py --force        # recompute every stage from scratch
    python run.py --stages data features   # run only selected stages

If ``data/raw/`` is empty the pipeline stops with clear download instructions.
"""

from __future__ import annotations

import argparse
import sys
import time

from src.config import load_config
from src import data, features, model, evaluate, plots, readme

STAGES = ["data", "features", "model", "evaluate", "plots", "readme"]


def main() -> int:
    ap = argparse.ArgumentParser(description="Agency MBS prepayment pipeline")
    ap.add_argument("--force", action="store_true",
                    help="recompute every stage, ignoring cached parquet/artifacts")
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES,
                    help="subset of stages to run (default: all)")
    ap.add_argument("--config", default=None, help="path to config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    force = args.force
    run = set(args.stages)
    t0 = time.time()

    print("=" * 70)
    print("Agency MBS Prepayment Model — pipeline")
    print("=" * 70)

    panel = feat = None
    try:
        if "data" in run:
            print("\n[1/6] BUILD PANEL")
            panel = data.build_panel(cfg, force=force)
        if "features" in run:
            print("\n[2/6] FEATURE ENGINEERING")
            feat = features.build_features(cfg, panel=panel, force=force)
        if "model" in run:
            print("\n[3/6] TRAIN MODELS")
            model.train(cfg, feat=feat, force=force)
        if "evaluate" in run:
            print("\n[4/6] EVALUATE + SCENARIO")
            evaluate.run_all(cfg)
        if "plots" in run:
            print("\n[5/6] FIGURES")
            plots.make_all(cfg)
        if "readme" in run:
            print("\n[6/6] README")
            readme.write_readme(cfg)
    except FileNotFoundError as exc:
        print("\n" + "!" * 70)
        print("PIPELINE STOPPED — missing input data:\n")
        print(exc)
        print("!" * 70)
        return 2

    # ---- final summary block ----------------------------------------------
    m = model.load_metrics(cfg)
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE  (%.1fs)" % (time.time() - t0))
    print("=" * 70)
    if m:
        print(f"  loan-months modeled     : {m.get('n_loan_months', '—'):,}"
              if isinstance(m.get("n_loan_months"), int) else
              f"  loan-months modeled     : {m.get('n_loan_months', '—')}")
        print(f"  held-out loan-months    : {m.get('n_loan_months_test', '—')}")
        print(f"  AUC  logistic / xgb     : {m.get('auc_logistic', '—')} / {m.get('auc_xgb', '—')}")
        print(f"  cohort CPR MAE (time)   : {m.get('cpr_mae_time_pts', '—')} CPR pts")
        print(f"  cohort CPR MAE (incent) : {m.get('cpr_mae_incentive_pts', '—')} CPR pts")
        print(f"  {m.get('scenario_shock_bps', -100)}bps shock -> CPR delta : "
              f"{m.get('scenario_delta_cpr_pts', '—')} CPR pts")
        print(f"  top drivers             : {', '.join(m.get('top_features', [])[:5])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
