"""Freddie Mac Single-Family Loan-Level Dataset (SFLLD) file layouts.

The files are pipe-delimited (``|``) with **no header row**. Freddie's layout has
grown across releases (columns appended at the end), so we define the *ordered*
column names per the published layout and then **select by name**, tolerating
extra or missing trailing columns. This keeps the loader working across vintages.

Two file types per vintage:
    historical_data_<YYYY>_origination  (a.k.a. the "origination" / acquisition file)
    historical_data_<YYYY>_time         (the monthly "performance" file)

References: Freddie Mac SFLLD "File Layout" and "Data Dictionary".
"""

from __future__ import annotations

import pandas as pd

# ---------------------------------------------------------------------------
# 4.1 Origination file layout (ordered). Newer releases append columns at the
# end (super_conforming_flag onward); older files simply stop earlier. Because
# we select by name after reading, both cases are handled.
# ---------------------------------------------------------------------------
ORIGINATION_COLUMNS = [
    "credit_score",                 # 1  FICO at origination
    "first_payment_date",           # 2  YYYYMM
    "first_time_homebuyer_flag",    # 3  Y/N/9
    "maturity_date",                # 4  YYYYMM
    "msa",                          # 5  MSA / metro division
    "mi_pct",                       # 6  mortgage insurance %
    "num_units",                    # 7
    "occupancy_status",            # 8  P/I/S
    "cltv",                         # 9  combined LTV
    "dti",                          # 10 debt-to-income
    "orig_upb",                     # 11 original unpaid principal balance
    "ltv",                          # 12 original LTV
    "orig_interest_rate",           # 13 note rate
    "channel",                      # 14 R/B/C/T
    "ppm_flag",                     # 15 prepayment penalty mortgage
    "amortization_type",            # 16 FRM/ARM (a.k.a. product type)
    "property_state",              # 17
    "property_type",                # 18 SF/CO/PU/MH/CP
    "postal_code",                  # 19
    "loan_seq_num",                 # 20 join key
    "loan_purpose",                 # 21 P/C/N (purchase/refi-cashout/refi-noc)
    "orig_loan_term",               # 22 months
    "num_borrowers",                # 23
    "seller_name",                  # 24
    "servicer_name",                # 25
    # ---- appended in later releases (kept if present) ----
    "super_conforming_flag",        # 26
    "pre_harp_loan_seq_num",        # 27
    "program_indicator",            # 28
    "harp_indicator",               # 29
    "property_valuation_method",    # 30
    "interest_only_indicator",      # 31
    "mi_cancellation_indicator",    # 32
]

# ---------------------------------------------------------------------------
# 4.2 Monthly performance ("time") file layout (ordered). We only *use* a
# handful of these (see PERF_KEEP), but the full order is needed to name
# columns positionally before selecting.
# ---------------------------------------------------------------------------
PERFORMANCE_COLUMNS = [
    "loan_seq_num",                 # 1  join key
    "monthly_reporting_period",     # 2  YYYYMM
    "current_actual_upb",           # 3
    "current_delinquency_status",   # 4  0,1,2,... or R (REO), XX
    "loan_age",                     # 5  months since first payment (seasoning)
    "remaining_months_to_maturity", # 6
    "defect_settlement_date",       # 7
    "modification_flag",            # 8  Y/N
    "zero_balance_code",            # 9  <-- the prepayment label lives here
    "zero_balance_effective_date",  # 10 YYYYMM
    "current_interest_rate",        # 11
    "current_deferred_upb",         # 12
    "ddlpi",                        # 13 due date of last paid installment
    "mi_recoveries",                # 14
    "net_sale_proceeds",            # 15
    "non_mi_recoveries",            # 16
    "total_expenses",               # 17
    "legal_costs",                  # 18
    "maintenance_costs",            # 19
    "taxes_and_insurance",          # 20
    "misc_expenses",                # 21
    "actual_loss_calc",             # 22
    "cumulative_modification_cost", # 23
    "step_modification_flag",       # 24
    "deferred_payment_plan",        # 25
    "estimated_ltv",                # 26 mark-to-market LTV (if present)
    "zero_balance_removal_upb",     # 27
    "delinquent_accrued_interest",  # 28
    "delinquency_due_to_disaster",  # 29
    "borrower_assistance_status",   # 30
    "current_month_modification_cost",  # 31
    "interest_bearing_upb",         # 32
]

# Columns actually carried forward from each file type (Section 4).
ORIG_KEEP = [
    "credit_score", "first_payment_date", "first_time_homebuyer_flag",
    "maturity_date", "msa", "mi_pct", "num_units", "occupancy_status",
    "cltv", "dti", "orig_upb", "ltv", "orig_interest_rate", "channel",
    "ppm_flag", "amortization_type", "property_state", "property_type",
    "postal_code", "loan_seq_num", "loan_purpose", "orig_loan_term",
    "num_borrowers", "seller_name", "servicer_name",
]
PERF_KEEP = [
    "loan_seq_num", "monthly_reporting_period", "current_actual_upb",
    "current_delinquency_status", "loan_age", "remaining_months_to_maturity",
    "modification_flag", "zero_balance_code", "zero_balance_effective_date",
    "current_interest_rate", "estimated_ltv",
]

# ---------------------------------------------------------------------------
# 4.3 Zero-balance code map (the prepayment label definition).
#
# A loan-month is a VOLUNTARY PREPAYMENT (y = 1) when zero_balance_code == '01'
# in that month. Every prior surviving month is y = 0. Any *other* termination
# code is treated as CENSORING: the loan is dropped after that month and is NOT
# labelled a prepayment. This rule is defined once, here, and used everywhere.
# ---------------------------------------------------------------------------
ZERO_BALANCE_CODES = {
    "01": "Prepaid or Matured",       # <-- POSITIVE LABEL (voluntary prepayment)
    "02": "Third Party Sale",
    "03": "Short Sale / Charge Off",
    "06": "Repurchase",
    "09": "REO Disposition",
    "15": "Non-performing note sale",
    "16": "Reperforming note sale",
}

PREPAY_CODE = "01"                    # the single positive-label code
# Codes that end the loan but are NOT voluntary prepayment -> censor.
CENSOR_CODES = {"02", "03", "06", "09", "15", "16"}


def normalize_zb_code(series: pd.Series) -> pd.Series:
    """Normalise zero-balance codes to two-char strings ('1' -> '01').

    Files variously store the code as '1', '01', '1.0', or blank. We coerce to a
    clean zero-padded string; blanks/NaN become '' (an actively-performing loan).
    """
    s = series.astype("string").str.strip()
    # Strip a stray trailing '.0' introduced if the column was read as float.
    s = s.str.replace(r"\.0$", "", regex=True)
    s = s.where(~s.isin(["", "nan", "None", "<NA>"]), other=pd.NA)
    # zero-pad numeric codes to width 2 ('1' -> '01', '15' stays '15')
    s = s.str.zfill(2)
    return s.fillna("")


def _n_fields(path: str, sep: str = "|") -> int:
    """Count delimited fields on the first non-empty line of a file."""
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if line.strip():
                return line.rstrip("\n").count(sep) + 1
    return 0


def infer_names(path: str, layout: list[str], sep: str = "|") -> list[str]:
    """Build a header list matching the actual field count in ``path``.

    Freddie appends columns over time, so a file may have fewer or more fields
    than ``layout``. We truncate or pad with generic ``extra_N`` names so the
    read never misaligns, then callers select the columns they need by name.
    """
    n = _n_fields(path, sep)
    if n <= 0:
        raise ValueError(f"Could not read any fields from {path!r}")
    if n <= len(layout):
        return layout[:n]
    return layout + [f"extra_{i}" for i in range(len(layout), n)]


def read_freddie(path: str, layout: list[str], keep: list[str],
                 sep: str = "|") -> pd.DataFrame:
    """Read one pipe-delimited Freddie file and return only ``keep`` columns.

    Read as strings first (so leading zeros / codes survive); numeric coercion
    happens later in :mod:`data`. Tolerant of extra/missing trailing columns.
    """
    names = infer_names(path, layout, sep)
    df = pd.read_csv(
        path, sep=sep, header=None, names=names,
        dtype=str, na_values=["", " "], keep_default_na=True,
        low_memory=False,
    )
    present = [c for c in keep if c in df.columns]
    return df[present].copy()
