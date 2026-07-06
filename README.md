# Agency MBS prepayment model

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

The current run covers 150,000 loans (3,085,092 loan-months),
trained on the 2022-2024 vintages with 2025 held out entirely. Every number below is read from `models/metrics.json`, which the
pipeline writes on each run, so the README can't drift from the actual results.

| | |
|---|---|
| AUC, XGBoost hazard model (out of sample) | 0.81 |
| AUC, logistic baseline | 0.74 |
| Cohort CPR error vs realized, month by month | 0.5 CPR pts |
| Cohort CPR error, by incentive bucket | 1.8 CPR pts |
| Projected CPR under a -100bps rate shock | 5.0% to 6.7% (+1.7 pts) |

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
-100bps move and re-runs the model. Projected portfolio CPR goes from
5.0% to 6.7%. That asymmetry is the point of the exercise: a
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
as the main model. The gap between them (0.74 vs 0.81 AUC) is
mostly XGBoost picking up interactions the linear model can't, like incentive
mattering less for seasoned, burned-out loans. SHAP handles attribution; top
drivers on the current data are loan_age, first_time_homebuyer_flag, credit_score, burnout.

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

The bigger caveat is regime coverage. Everything in the panel was originated in
2022 or later, so almost every loan is out of the money and realized prepayment
is mostly housing turnover, not refinancing. The deep in-the-money part of the
S-curve is estimated from thin data. The first improvement I'd make is adding
a couple of pre-2020 vintages whose performance history runs through the
2020-21 refi wave, so the model actually gets to see a refinancing episode.

Source code is MIT-licensed. The Freddie Mac data has its own terms and isn't
redistributed here.
