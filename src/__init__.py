"""Agency MBS prepayment model — source package.

Modules:
    config    -- load config.yaml into an attribute-accessible object
    schema    -- Freddie Mac file layouts + zero-balance-code label map
    data      -- build the discrete-time loan-month hazard panel
    features  -- refi incentive, seasoning, burnout, seasonality, statics
    model     -- logistic + XGBoost hazard models; SMM -> CPR; artifacts
    evaluate  -- AUC/logloss, CPR backtest, S-curve, SHAP, rate-shock scenario
    plots     -- all figures (matplotlib/seaborn PNGs + Plotly + animated GIF)
"""

__all__ = ["config", "schema", "data", "features", "model", "evaluate", "plots"]
