"""Build the discrete-time hazard panel from Freddie Mac loan-level files.

Output: one row per loan per performance month, up to and including the loan's
termination month, with a binary label ``y`` = voluntary prepayment that month
(zero_balance_code == '01'). Other terminations are censored (loan dropped after
that month, never labelled prepay). See :mod:`src.schema` for the label rule.
"""

from __future__ import annotations

import glob
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from . import schema

# ---------------------------------------------------------------------------
# Sentinel / missing-value codes used by Freddie (map to NaN). Blank already
# reads as NaN; these are the "unknown" numeric fillers per the data dictionary.
# ---------------------------------------------------------------------------
SENTINELS = {
    "credit_score": [9999],
    "mi_pct": [999],
    "dti": [999],
    "cltv": [999],
    "ltv": [999],
    "num_borrowers": [99],
    "estimated_ltv": [999],
}

# Columns coerced to numeric after the string read.
NUMERIC_COLS = [
    "credit_score", "mi_pct", "num_units", "cltv", "dti", "orig_upb", "ltv",
    "orig_interest_rate", "orig_loan_term", "num_borrowers",
    "current_actual_upb", "loan_age", "remaining_months_to_maturity",
    "current_interest_rate", "estimated_ltv",
]

# Filename tokens that identify each file type (case-insensitive substring).
_ORIG_TOKENS = ("origination", "_orig", "acquisition", "sample_orig")
_PERF_TOKENS = ("time", "svcg", "performance", "_perf", "sample_svcg")


def _classify(fname: str) -> str | None:
    low = fname.lower()
    # performance markers take priority ("historical_data_time_..." also
    # contains no 'orig', but a stray path might; check perf first).
    if any(tok in low for tok in _PERF_TOKENS):
        return "perf"
    if any(tok in low for tok in _ORIG_TOKENS):
        return "orig"
    return None


def _vintage(fname: str) -> str | None:
    """Extract a vintage key (origination year) from the filename."""
    m = re.search(r"(19|20)\d{2}", fname)
    return m.group(0) if m else None


def discover_files(raw_dir: str) -> dict[str, dict[str, list[str]]]:
    """Return ``{vintage: {'orig': [...], 'perf': [...]}}`` for paired files."""
    # recursive: files may sit directly in data/raw/ or in per-vintage subfolders
    paths = sorted(
        p for p in glob.glob(os.path.join(raw_dir, "**", "*"), recursive=True)
        if os.path.isfile(p)
    )

    groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"orig": [], "perf": []})
    for p in paths:
        base = os.path.basename(p)
        if base.startswith(".") or base.endswith((".parquet", ".md", ".yaml", ".yml")):
            continue
        if base.lower() == "pmms.csv":
            continue
        kind = _classify(base)
        vint = _vintage(base)
        if kind is None or vint is None:
            continue
        groups[vint][kind].append(p)

    # keep only vintages with both an origination and a performance file
    return {v: d for v, d in sorted(groups.items()) if d["orig"] and d["perf"]}


_MISSING_DATA_MSG = """
No paired Freddie Mac files found in {raw_dir!r}.

This pipeline reads loan-level files you place there manually (they are behind a
free Freddie Mac 'Clarity Data Intelligence' login and cannot be scripted past).

  1. Download 2-4 vintage sample pairs of the Single-Family Loan-Level Dataset
     (each vintage = one origination file + one monthly performance file), or
     grab the Kaggle mirror of the sample data.
  2. Drop the pipe-delimited files into {raw_dir!r}. The loader auto-detects
     origination vs performance files by name (tokens like 'orig'/'time').
  3. Add a monthly 30-yr mortgage-rate file at data/raw/pmms.csv (columns
     date,rate) or let the pipeline pull FRED MORTGAGE30US automatically.

Re-run `python run.py` once the files are in place.
""".strip()


def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            for sentinel in SENTINELS.get(col, []):
                df.loc[df[col] == sentinel, col] = np.nan
    return df


def _read_orig_universe(files: dict[str, dict[str, list[str]]]) -> pd.DataFrame:
    """Read every origination file (cheap: one row per loan), tag the vintage."""
    frames = []
    for vint, d in files.items():
        for path in d["orig"]:
            odf = schema.read_freddie(path, schema.ORIGINATION_COLUMNS, schema.ORIG_KEEP)
            odf["vintage"] = int(vint)
            frames.append(odf)
    orig = pd.concat(frames, ignore_index=True)
    orig = orig.dropna(subset=["loan_seq_num"]).drop_duplicates("loan_seq_num", keep="first")
    return orig


def _read_perf_for_ids(paths: list[str], keep_ids: set[str],
                       chunksize: int = 1_000_000) -> pd.DataFrame:
    """Stream performance files in chunks, keeping only sampled loans (memory-safe)."""
    frames = []
    for path in paths:
        names = schema.infer_names(path, schema.PERFORMANCE_COLUMNS)
        present = [c for c in schema.PERF_KEEP if c in names]
        reader = pd.read_csv(
            path, sep="|", header=None, names=names, usecols=present,
            dtype=str, na_values=["", " "], keep_default_na=True,
            chunksize=chunksize, low_memory=False,
        )
        for chunk in reader:
            frames.append(chunk[chunk["loan_seq_num"].isin(keep_ids)])
    if not frames:
        return pd.DataFrame(columns=schema.PERF_KEEP)
    return pd.concat(frames, ignore_index=True)


def build_panel(cfg, force: bool = False) -> pd.DataFrame:
    """Build (or load cached) the loan-month hazard panel and save to parquet."""
    out_path = os.path.join(cfg.processed_dir, "panel.parquet")
    if os.path.exists(out_path) and not force:
        panel = pd.read_parquet(out_path)
        print(f"[data] loaded cached panel: {len(panel):,} loan-months "
              f"({panel['loan_seq_num'].nunique():,} loans) from {out_path}")
        return panel

    files = discover_files(cfg.raw_dir)
    if not files:
        raise FileNotFoundError(_MISSING_DATA_MSG.format(raw_dir=cfg.raw_dir))
    print(f"[data] discovered vintages: {', '.join(sorted(files))}")

    # 1-3. origination universe + loan-level sampling ------------------------
    orig = _read_orig_universe(files)
    n_avail = len(orig)
    rng = np.random.default_rng(cfg.seed)
    n_take = min(cfg.data.n_loans, n_avail)
    if n_take < n_avail:
        idx = rng.choice(n_avail, size=n_take, replace=False)
        orig = orig.iloc[np.sort(idx)].reset_index(drop=True)
    keep_ids = set(orig["loan_seq_num"])
    print(f"[data] sampled {len(keep_ids):,} loans of {n_avail:,} available "
          f"(seed={cfg.seed})")

    # 4. read performance for sampled loans, then join origination -----------
    perf_paths = [p for d in files.values() for p in d["perf"]]
    perf = _read_perf_for_ids(perf_paths, keep_ids)
    if perf.empty:
        raise ValueError(
            "Performance files contained no rows for the sampled loans. "
            "Check that origination and performance files are the same vintages."
        )
    perf["zb_code"] = schema.normalize_zb_code(perf["zero_balance_code"])
    df = perf.merge(orig, on="loan_seq_num", how="inner", suffixes=("", "_orig"))

    # 5. build the panel: sort, truncate at first termination, label y -------
    df["monthly_reporting_period"] = pd.to_numeric(
        df["monthly_reporting_period"], errors="coerce"
    ).astype("Int64")
    df = df.dropna(subset=["monthly_reporting_period"])
    df = df.sort_values(["loan_seq_num", "monthly_reporting_period"])

    df["terminal"] = df["zb_code"].ne("")
    # rows strictly after the first terminal month within each loan are dropped
    post = df.groupby("loan_seq_num")["terminal"].transform(
        lambda s: s.shift(1, fill_value=False).cumsum() > 0
    )
    panel = df.loc[~post].copy()
    panel["y"] = (panel["zb_code"] == schema.PREPAY_CODE).astype(int)

    # 6. cleaning: numeric coercion + sentinels + derived date parts ---------
    panel = _coerce_numeric(panel)
    panel["rpt_year"] = (panel["monthly_reporting_period"] // 100).astype("int64")
    panel["rpt_month"] = (panel["monthly_reporting_period"] % 100).astype("int64")
    # drop rows missing core fields needed downstream
    core = ["orig_interest_rate", "loan_age", "monthly_reporting_period"]
    before = len(panel)
    panel = panel.dropna(subset=core)
    panel = panel[(panel["rpt_month"] >= 1) & (panel["rpt_month"] <= 12)]
    dropped = before - len(panel)

    # 7. save + report -------------------------------------------------------
    panel = panel.reset_index(drop=True)
    panel.to_parquet(out_path, index=False)

    n_loans = panel["loan_seq_num"].nunique()
    n_lm = len(panel)
    prepay_rate = panel["y"].mean()
    print(f"[data] panel: {n_lm:,} loan-months | {n_loans:,} loans | "
          f"dropped {dropped:,} rows missing core fields")
    print(f"[data] overall monthly prepay rate: {prepay_rate:.4%} "
          f"(prepay events: {int(panel['y'].sum()):,})")
    print(f"[data] saved -> {out_path}")
    return panel
