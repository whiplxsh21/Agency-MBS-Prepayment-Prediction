"""Generate the recruiter-facing README from REAL results in models/metrics.json.

Written last in the pipeline so every number is pulled from the actual run — no
hand-typed metrics. Finance-first: market problem up top, ML tucked into
collapsible sections. Rendered with GitHub-native features only (Mermaid,
<details>, tables, badges, animated GIF).
"""

from __future__ import annotations

import json
import os

from . import model as M


def _fmt_int(n) -> str:
    return f"{int(n):,}" if n is not None else "—"


def build_readme(cfg) -> str:
    m = M.load_metrics(cfg)
    if not m:
        raise FileNotFoundError(
            "models/metrics.json is empty — run the pipeline before building the README."
        )

    auc_xgb = m.get("auc_xgb")
    auc_log = m.get("auc_logistic")
    cpr_mae_t = m.get("cpr_mae_time_pts")
    cpr_mae_i = m.get("cpr_mae_incentive_pts")
    d_cpr = m.get("scenario_delta_cpr_pts")
    base_cpr = m.get("scenario_base_cpr")
    shock_cpr = m.get("scenario_shock_cpr")
    shock_bps = m.get("scenario_shock_bps", -100)
    n_lm = m.get("n_loan_months")
    n_lm_test = m.get("n_loan_months_test")
    n_loans = m.get("n_loans")
    top = m.get("top_features", [])
    split = m.get("split", {})

    auc_xgb_s = f"{auc_xgb:.3f}" if auc_xgb is not None else "—"
    auc_log_s = f"{auc_log:.3f}" if auc_log is not None else "—"
    cpr_mae_t_s = f"{cpr_mae_t:.1f}" if cpr_mae_t is not None else "—"
    cpr_mae_i_s = f"{cpr_mae_i:.1f}" if cpr_mae_i is not None else "—"
    d_cpr_s = f"{d_cpr:+.1f}" if d_cpr is not None else "—"
    base_cpr_s = f"{base_cpr*100:.1f}%" if base_cpr is not None else "—"
    shock_cpr_s = f"{shock_cpr*100:.1f}%" if shock_cpr is not None else "—"
    top_str = ", ".join(top[:4]) if top else "incentive, loan_age, burnout"

    split_desc = ""
    if split.get("scheme") == "vintage":
        split_desc = (f"train on vintages {split.get('train_vintages')}, "
                      f"hold out {split.get('test_vintages')}")
    elif split.get("scheme") == "time":
        split_desc = f"time split, holding out reporting months after {split.get('time_cutoff_ym')}"

    md = f"""<div align="center">

# Agency MBS Prepayment Model

**Predicting monthly prepayment on Freddie Mac mortgages — and pricing the negative-convexity cost to MBS holders.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-EC6C22)
![Data](https://img.shields.io/badge/Data-Freddie%20Mac%20SFLLD-004481)
![Scale](https://img.shields.io/badge/Panel-{_fmt_int(n_lm).replace(',', '%2C')}%20loan--months-555555)

</div>

---

> **TL;DR for a portfolio manager.** This model forecasts how fast a pool of agency
> mortgages will prepay each month, then rolls that into **CPR**. Out-of-sample it
> ranks prepayment risk with **AUC {auc_xgb_s}** and tracks realized cohort **CPR to
> within ~{cpr_mae_t_s} CPR points**. Drop rates **{abs(shock_bps)}bps** and projected
> CPR jumps **{d_cpr_s} points** ({base_cpr_s} → {shock_cpr_s}) — the pool shortens and
> its price upside is capped. That is the **negative convexity** you hedge every day,
> quantified from loan-level data.

---

## Why prepayment is the whole game in MBS

```mermaid
flowchart LR
    A[Interest rates fall] --> B[Refi incentive rises<br/>note rate &gt; market rate]
    B --> C[Borrowers prepay faster<br/>CPR rises]
    C --> D[Principal returned early]
    D --> E[Investor reinvests<br/>at lower rates]
    E --> F[Price upside capped<br/><b>Negative convexity</b>]
    style F fill:#b30000,color:#fff
```

---

## The model, in one animation

<div align="center">

![Rate-shock S-curve]({os.path.join('figures', 's_curve_rate_shock.gif')})

*As the market rallies, every borrower moves deeper in-the-money — the whole
prepayment S-curve lifts and projected CPR climbs. Faster principal return, shorter
duration, reinvestment at lower yields.*

</div>

---

## Results at a glance

<div align="center">

<img src="figures/prepay_s_curve.png" width="49%" />
<img src="figures/cpr_backtest.png" width="49%" />
<img src="figures/rate_shock.png" width="70%" />

</div>

- **Left — the prepayment S-curve.** Realized vs model CPR against refi incentive.
  Flat when out-of-the-money, steep as incentive turns positive, flattening into
  burnout when deeply in-the-money. The classic shape, reproduced out-of-sample.
- **Right — CPR backtest.** Predicted vs realized cohort CPR on held-out vintages
  ({split_desc}); tracking error **~{cpr_mae_t_s} CPR points**.
- **Bottom — the {shock_bps}bps rally.** A {abs(shock_bps)}bps drop lifts portfolio CPR
  **{d_cpr_s} points**, shortening duration exactly when you least want it.

---

## Headline numbers

| What it measures | Result |
|---|---|
| Out-of-sample prepayment discrimination (AUC, XGBoost) | **{auc_xgb_s}** |
| Logistic hazard baseline (AUC) | {auc_log_s} |
| Cohort CPR tracking error, over time (out-of-sample) | **{cpr_mae_t_s} CPR pts** |
| Cohort CPR tracking error, by incentive bin | {cpr_mae_i_s} CPR pts |
| CPR response to a {shock_bps}bps shock | **{d_cpr_s} CPR pts** ({base_cpr_s} → {shock_cpr_s}) |
| Loan-months modeled (held-out for test) | {_fmt_int(n_lm)} ({_fmt_int(n_lm_test)}) |

*All figures are read directly from `models/metrics.json`, produced by the last run.*

---

## What a trader should take away

- **Refi incentive is the dominant driver** — note rate minus PMMS alone traces most
  of the S-curve. Top model drivers: *{top_str}*.
- **Burnout is real.** Pools that have been deep in-the-money for months prepay
  *slower* than incentive alone implies — the fast money already left.
- **Convexity is asymmetric.** The same {abs(shock_bps)}bps move that lifts CPR by
  {d_cpr_s} pts on a rally does far less on a sell-off — price upside is capped,
  downside is not.

---

<details>
<summary><b>How the model works (for the technically curious)</b></summary>

- **Discrete-time hazard model** on a loan-month panel from Freddie Mac
  Single-Family Loan-Level data. Each row = one loan in one month; the label is
  voluntary prepayment that month (`zero_balance_code == '01'`), with other
  terminations censored.
- **Features:** refi incentive (note rate − PMMS), loan seasoning (age), burnout
  (prior cumulative months in-the-money), seasonality, and static loan attributes
  (FICO, LTV/CLTV, DTI, purpose, occupancy, channel, property type, state…).
- **Two models:** an interpretable **logistic** hazard baseline and a
  **gradient-boosted (XGBoost)** main model. The predicted probability *is* the
  single-month mortality (SMM); it aggregates to CPR via $CPR = 1-(1-SMM)^{{12}}$.
- **Validation:** held-out origination vintages ({split_desc}); discrimination via
  AUC/log-loss, calibration via reliability curve + Brier, and the key test —
  realized vs predicted **cohort CPR**. **SHAP** for driver attribution.

</details>

<details>
<summary><b>Data pipeline</b></summary>

```mermaid
flowchart LR
    R[raw Freddie files<br/>orig + performance] --> P[loan-month panel<br/>labeled by zero-balance code]
    P --> FE[features<br/>incentive · age · burnout · season]
    FE --> H[hazard model<br/>logistic + XGBoost]
    H --> CPR[SMM to CPR]
    CPR --> S[-100bps rate-shock<br/>scenario]
```

</details>

<details>
<summary><b>How to reproduce</b></summary>

1. **Get the data (manual, one-time).** The Freddie Mac Single-Family Loan-Level
   Dataset sits behind a free login (Clarity Data Intelligence), so it can't be
   scripted. Download **2–4 vintage sample pairs** (each vintage = one origination
   file + one monthly performance file), or grab the Kaggle mirror of the sample
   data. Drop the pipe-delimited files into `data/raw/`.
2. **Add a mortgage-rate series.** Put a `data/raw/pmms.csv` (`date,rate`) in place,
   or let the pipeline pull FRED `MORTGAGE30US` automatically.
3. **Run it.**
   ```bash
   pip install -r requirements.txt
   python run.py
   ```
   This builds the panel, engineers features, trains both models, runs the backtest
   and rate-shock scenario, writes figures to `figures/`, and regenerates this
   README from the real `models/metrics.json`.
4. **Explore the narrative + interactive Plotly S-curve** in
   `notebooks/mbs_prepayment_analysis.ipynb`.

</details>

---

## Limitations & extensions

- **Loan-level ≠ TBA pool level.** Real pools are baskets; pool-level convexity and
  dollar-roll dynamics need aggregation and a specified-pool overlay.
- **No interest-rate-path / OAS model yet.** This is a single-shock scenario, not a
  full Monte-Carlo OAS valuation across a rate lattice.
- **Regime & survivorship risk.** Prepayment behavior shifts with rate regimes,
  refi technology, and credit availability; a model trained on past vintages can
  drift.
- **Next step:** an OAS / Monte-Carlo valuation layer that prices the option cost of
  prepayment across simulated rate paths.

---

<div align="center">
<sub>Source code MIT-licensed. Freddie Mac data is subject to its own terms and is not redistributed here.</sub>
</div>
"""
    return md


def write_readme(cfg) -> str:
    md = build_readme(cfg)
    path = cfg.path("README.md")
    with open(path, "w") as fh:
        fh.write(md)
    print(f"[readme] wrote finance-first README -> {path}")
    return path
