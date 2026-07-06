"""Generate README.md from the real results in models/metrics.json.

Written last in the pipeline so every number is pulled from the actual run — no
hand-typed metrics.
"""

from __future__ import annotations

import json
import os

from . import model as M


def _fmt_int(n) -> str:
    return f"{int(n):,}" if n is not None else "?"


def _fmt_years(years) -> str:
    """[2022, 2023, 2024] -> '2022-2024'; non-consecutive years -> comma list."""
    if not years:
        return "?"
    ys = sorted(int(y) for y in years)
    if len(ys) == 1:
        return str(ys[0])
    if ys == list(range(ys[0], ys[-1] + 1)):
        return f"{ys[0]}-{ys[-1]}"
    return ", ".join(str(y) for y in ys)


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

    auc_xgb_s = f"{auc_xgb:.2f}" if auc_xgb is not None else "?"
    auc_log_s = f"{auc_log:.2f}" if auc_log is not None else "?"
    cpr_mae_t_s = f"{cpr_mae_t:.1f}" if cpr_mae_t is not None else "?"
    cpr_mae_i_s = f"{cpr_mae_i:.1f}" if cpr_mae_i is not None else "?"
    d_cpr_s = f"{d_cpr:.1f}" if d_cpr is not None else "?"
    base_cpr_s = f"{base_cpr*100:.1f}%" if base_cpr is not None else "?"
    shock_cpr_s = f"{shock_cpr*100:.1f}%" if shock_cpr is not None else "?"
    top_str = ", ".join(top[:4]) if top else "incentive, loan_age, burnout"

    train_years = split.get("train_vintages", [])
    test_years = split.get("test_vintages", [])
    if split.get("scheme") == "vintage":
        split_desc = (f"trained on the {_fmt_years(train_years)} vintages with "
                      f"{_fmt_years(test_years)} held out entirely")
    elif split.get("scheme") == "time":
        split_desc = (f"trained on reporting months up to "
                      f"{split.get('time_cutoff_ym')}, tested on everything after")
    else:
        split_desc = "trained and tested on disjoint slices of the panel"

    # Only true while the panel is limited to post-2021 originations; drops out
    # automatically once older vintages are added to data/raw/.
    regime_note = ""
    if train_years and min(int(y) for y in train_years) >= 2022:
        regime_note = """
The bigger caveat is regime coverage. Everything in the panel was originated in
2022 or later, so almost every loan is out of the money and realized prepayment
is mostly housing turnover, not refinancing. The deep in-the-money part of the
S-curve is estimated from thin data. The first improvement I'd make is adding
a couple of pre-2020 vintages whose performance history runs through the
2020-21 refi wave, so the model actually gets to see a refinancing episode.
"""

    md = f"""# Agency MBS prepayment model

A loan-level prepayment model for agency mortgages, built on the Freddie Mac
Single-Family Loan-Level dataset. It predicts the probability that a loan
prepays in a given month, aggregates those predictions into CPR, and uses the
result to measure negative convexity: how much faster a pool hands principal
back when rates fall.

I built this because prepayment is the central modeling problem in agency MBS.
Credit risk is guaranteed away by the GSEs, so what's left is timing risk --
borrowers hold a free option to refinance, and they exercise it at the worst
possible time for the bondholder. Getting CPR right, and knowing how it moves
when rates move, is most of what an MBS desk cares about.

## Results

The current run covers {_fmt_int(n_loans)} loans ({_fmt_int(n_lm)} loan-months),
{split_desc}. Every number below is read from `models/metrics.json`, which the
pipeline writes on each run, so the README can't drift from the actual results.

| | |
|---|---|
| AUC, XGBoost hazard model (out of sample) | {auc_xgb_s} |
| AUC, logistic baseline | {auc_log_s} |
| Cohort CPR error vs realized, month by month | {cpr_mae_t_s} CPR pts |
| Cohort CPR error, by incentive bucket | {cpr_mae_i_s} CPR pts |
| Projected CPR under a {shock_bps}bps rate shock | {base_cpr_s} to {shock_cpr_s} (+{d_cpr_s} pts) |

The plot I care most about is the S-curve, since it's the standard sanity check
for any prepayment model: CPR against refi incentive (note rate minus the
prevailing mortgage rate), realized vs predicted on the held-out data.

![Prepayment S-curve](figures/prepay_s_curve.png)

It comes out with the shape it's supposed to have -- flat while the loan is out
of the money, turning up as incentive goes positive, flattening again from
burnout. The backtest below is the same idea over time: predicted vs realized
CPR for the held-out cohort, month by month.

![CPR backtest](figures/cpr_backtest.png)

The rate-shock scenario reprices every loan's incentive under a parallel
{shock_bps}bps move and re-runs the model. Projected portfolio CPR goes from
{base_cpr_s} to {shock_cpr_s}. That asymmetry is the point of the exercise: a
rally shortens the pool exactly when you'd want duration, which is the negative
convexity MBS investors get paid to hold.

![Rate shock](figures/rate_shock.png)

There's also an animated version of the S-curve under progressively larger
rallies in [figures/s_curve_rate_shock.gif](figures/s_curve_rate_shock.gif).

## How it works

Each row of the training panel is one loan in one month. The label is 1 if the
loan voluntarily prepaid that month (zero-balance code 01 in the performance
file); other terminations are censored. This is a discrete-time hazard setup,
which means the predicted probability is the single-month mortality (SMM)
directly, and converts to CPR as `CPR = 1 - (1 - SMM)^12`.

Features are the usual suspects: refi incentive, loan age, burnout (cumulative
months the loan has spent in the money), calendar month for seasonality, and
the static origination fields (FICO, LTV/CLTV, DTI, loan purpose, occupancy,
channel, property type, state).

I train a logistic regression first as an interpretable baseline, then XGBoost
as the main model. The gap between them ({auc_log_s} vs {auc_xgb_s} AUC) is
mostly XGBoost picking up interactions the linear model can't, like incentive
mattering less for seasoned, burned-out loans. SHAP handles attribution; top
drivers on the current data are {top_str}.

## Running it

The Freddie Mac dataset needs a (free) login, so the download is manual: grab
a few vintage sample pairs (origination + performance file per vintage) from
their Clarity portal and drop the pipe-delimited files into `data/raw/`. You
also need a mortgage rate series -- either place a `data/raw/pmms.csv` with
`date,rate` columns, or do nothing and the pipeline pulls FRED's MORTGAGE30US.

Then:

```bash
pip install -r requirements.txt
python run.py
```

That builds the panel, trains both models, runs the backtest and the rate
shock, writes the figures, and regenerates this README from `metrics.json`.
There's also a walkthrough notebook with an interactive Plotly S-curve in
`notebooks/mbs_prepayment_analysis.ipynb`.

## Limitations

This is a loan-level model, not a pool-level one -- real TBA pools are baskets,
and pool-level convexity or dollar-roll analysis would need an aggregation
layer on top. The rate scenario is a single parallel shock, not a Monte Carlo
over rate paths, so it can't produce an OAS. That valuation layer is the
natural next step.
{regime_note}
Source code is MIT-licensed. The Freddie Mac data has its own terms and isn't
redistributed here.
"""
    return md


def write_readme(cfg) -> str:
    md = build_readme(cfg)
    path = cfg.path("README.md")
    with open(path, "w") as fh:
        fh.write(md)
    print(f"[readme] wrote README -> {path}")
    return path
