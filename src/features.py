"""Feature engineering for the loan-month hazard panel.

Every feature is known **as of month t** (no look-ahead). The dominant driver is
the refinancing incentive: note rate minus the prevailing PMMS market rate.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Feature registry — one place that downstream model / evaluate code reads from.
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "incentive",            # note rate - PMMS  (dominant driver)
    "loan_age",             # seasoning
    "burnout",              # prior cumulative exposure to refi incentive
    "credit_score",
    "ltv",
    "cltv",
    "dti",
    "orig_upb",
    "orig_loan_term",
    "num_borrowers",
    "current_interest_rate",
    "season_sin",           # cyclical calendar-month encoding
    "season_cos",
]

CATEGORICAL_FEATURES = [
    "occupancy_status",
    "loan_purpose",
    "channel",
    "property_type",
    "num_units",
    "property_state",
    "first_time_homebuyer_flag",
    "season_month",         # 1-12, treated categorically for the tree model
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "y"


# ---------------------------------------------------------------------------
# PMMS (30-yr fixed mortgage rate) loading
# ---------------------------------------------------------------------------
_PMMS_MSG = """
Could not obtain the PMMS 30-year mortgage-rate series.

Provide it one of two ways:
  (a) place a CSV at {path!r} with columns  date,rate  (monthly or weekly), or
  (b) allow an automatic FRED pull of series MORTGAGE30US (needs internet and
      the optional `pandas-datareader` package).

The refinancing-incentive feature (note rate - PMMS) cannot be built without it.
""".strip()


def load_pmms(cfg) -> pd.DataFrame:
    """Return a monthly PMMS series indexed by ``ym`` (YYYYMM int), column ``pmms_rate``.

    Path (a): read data/raw/pmms.csv if present. Path (b): pull FRED MORTGAGE30US
    via pandas-datareader and cache it to data/raw/pmms.csv. Fail clearly if both
    are unavailable.
    """
    raw_path = os.path.join(cfg.raw_dir, "pmms.csv")

    if os.path.exists(raw_path):
        pm = pd.read_csv(raw_path)
        pm.columns = [c.strip().lower() for c in pm.columns]
        if not {"date", "rate"}.issubset(pm.columns):
            raise ValueError(f"{raw_path} must have columns 'date,rate'")
        pm["date"] = pd.to_datetime(pm["date"], errors="coerce")
        pm["rate"] = pd.to_numeric(pm["rate"], errors="coerce")
        pm = pm.dropna(subset=["date", "rate"])
        print(f"[features] loaded PMMS from {raw_path} ({len(pm)} rows)")
    else:
        try:
            from pandas_datareader import data as pdr  # optional dependency
            print("[features] pmms.csv not found; pulling FRED MORTGAGE30US ...")
            fred = pdr.DataReader("MORTGAGE30US", "fred",
                                  start="1990-01-01").reset_index()
            fred.columns = ["date", "rate"]
            fred.to_csv(raw_path, index=False)
            pm = fred
            print(f"[features] cached FRED PMMS -> {raw_path} ({len(pm)} rows)")
        except Exception as exc:  # network off / package missing / API change
            raise RuntimeError(_PMMS_MSG.format(path=raw_path)) from exc

    # resample weekly -> monthly mean, key by YYYYMM
    monthly = (
        pm.set_index("date")["rate"].resample("MS").mean().dropna().reset_index()
    )
    monthly["ym"] = monthly["date"].dt.year * 100 + monthly["date"].dt.month
    monthly = monthly.rename(columns={"rate": "pmms_rate"})[["ym", "pmms_rate"]]
    return monthly


def build_features(cfg, panel: pd.DataFrame | None = None,
                   force: bool = False) -> pd.DataFrame:
    """Attach engineered features to the panel; cache to features.parquet."""
    out_path = os.path.join(cfg.processed_dir, "features.parquet")
    if os.path.exists(out_path) and not force and panel is None:
        feat = pd.read_parquet(out_path)
        print(f"[features] loaded cached features: {len(feat):,} rows from {out_path}")
        return feat

    if panel is None:
        panel = pd.read_parquet(os.path.join(cfg.processed_dir, "panel.parquet"))
    df = panel.copy()

    # --- incentive = note rate - PMMS(month t) ------------------------------
    pmms = load_pmms(cfg)
    df = df.merge(pmms, left_on="monthly_reporting_period", right_on="ym", how="left")
    if df["pmms_rate"].isna().mean() > 0.5:
        print("[features] WARNING: >50% of loan-months have no PMMS match — "
              "check that the PMMS date range covers your vintages.")
    df["incentive"] = df["orig_interest_rate"] - df["pmms_rate"]

    # --- burnout: cumulative months ITM *prior to* t (no look-ahead) --------
    # inclusive cumsum minus the current month == strictly-prior exposure.
    thr = cfg.features.burnout_incentive_threshold
    df = df.sort_values(["loan_seq_num", "monthly_reporting_period"])
    itm = (df["incentive"] > thr).astype(int)
    inclusive = itm.groupby(df["loan_seq_num"]).cumsum()
    df["burnout"] = (inclusive - itm).astype(int)

    # --- seasonality: calendar month + cyclical encoding --------------------
    df["season_month"] = df["rpt_month"].astype(int)
    df["season_sin"] = np.sin(2 * np.pi * df["season_month"] / 12.0)
    df["season_cos"] = np.cos(2 * np.pi * df["season_month"] / 12.0)

    # --- static categoricals: normalise to clean string categories ----------
    for col in ["occupancy_status", "loan_purpose", "channel", "property_type",
                "first_time_homebuyer_flag", "property_state"]:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip().fillna("U").replace("", "U")
    df["num_units"] = pd.to_numeric(df["num_units"], errors="coerce").fillna(1).astype(int).astype(str)

    # drop rows where the dominant driver is undefined (no PMMS match)
    before = len(df)
    df = df.dropna(subset=["incentive"]).reset_index(drop=True)
    print(f"[features] dropped {before - len(df):,} rows with no PMMS/incentive match")

    df.to_parquet(out_path, index=False)
    print(f"[features] wrote {len(df):,} rows x {len(FEATURES)} features -> {out_path}")
    print(f"[features] incentive range: [{df['incentive'].min():.2f}, "
          f"{df['incentive'].max():.2f}] ; mean burnout: {df['burnout'].mean():.1f}")
    return df
