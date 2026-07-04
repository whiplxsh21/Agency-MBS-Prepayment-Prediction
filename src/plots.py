"""Figure generation. Reads the cached evaluation bundle and renders every PNG,
the animated rate-shock GIF, and (for the notebook) an interactive Plotly S-curve.

Palette is the Okabe-Ito colorblind-safe set. All charts are labeled in finance
terms (CPR, incentive, bps) so a markets reader can read them without context.
"""

from __future__ import annotations

import io
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Okabe-Ito colorblind-safe palette
C_REAL = "#0072B2"   # blue   — realized / actual
C_PRED = "#E69F00"   # orange — model predicted
C_SHOCK = "#D55E00"  # vermillion — rate-shock scenario
C_GREY = "#555555"


def _style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 11,
        "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
        "axes.spines.right": False, "figure.autolayout": True,
    })


def _load_bundle(cfg):
    return joblib.load(os.path.join(cfg.processed_dir, "eval.joblib"))


def _fig(cfg, name):
    return os.path.join(cfg.figures_dir, name)


# ---------------------------------------------------------------------------
# 1. Prepayment S-curve (hero) — realized vs predicted CPR vs incentive
# ---------------------------------------------------------------------------
def plot_s_curve(cfg, bundle):
    s = bundle["scurve"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(s["mid"], s["realized_cpr"] * 100, "o-", color=C_REAL,
            label="Realized CPR (out-of-sample)", lw=2, ms=5)
    ax.plot(s["mid"], s["pred_cpr"] * 100, "s--", color=C_PRED,
            label="Model-predicted CPR", lw=2, ms=4)
    ax.axvline(0, color=C_GREY, ls=":", lw=1)
    ax.set_xlabel("Refinancing incentive  (note rate − PMMS, %)")
    ax.set_ylabel("CPR  (annualized, %)")
    ax.set_title("Prepayment S-curve — CPR vs refi incentive")
    ax.legend(frameon=False)
    fig.savefig(_fig(cfg, "prepay_s_curve.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. CPR backtest over time (out-of-sample)
# ---------------------------------------------------------------------------
def plot_cpr_backtest(cfg, bundle):
    t = bundle["cpr_time"].copy()
    t["date"] = pd.to_datetime(t["monthly_reporting_period"].astype(int).astype(str),
                               format="%Y%m")
    t = t.sort_values("date")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t["date"], t["realized_cpr"] * 100, "o-", color=C_REAL,
            label="Realized CPR", lw=2, ms=4)
    ax.plot(t["date"], t["pred_cpr"] * 100, "s--", color=C_PRED,
            label="Predicted CPR", lw=2, ms=3)
    mae = bundle["cpr_time_mae"] * 100
    ax.set_xlabel("Reporting month (held-out vintage)")
    ax.set_ylabel("CPR  (annualized, %)")
    ax.set_title(f"Out-of-sample CPR backtest  (MAE = {mae:.2f} CPR pts)")
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.savefig(_fig(cfg, "cpr_backtest.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Feature importance — SHAP summary if available, else gain
# ---------------------------------------------------------------------------
def plot_feature_importance(cfg, bundle):
    shap_info = bundle.get("shap")
    if shap_info is not None:
        try:
            import shap
            plt.figure(figsize=(8, 6))
            shap.summary_plot(shap_info["values"], shap_info["X"],
                              feature_names=shap_info["names"], show=False,
                              max_display=15, plot_size=None)
            plt.title("SHAP driver attribution (XGBoost)")
            plt.tight_layout()
            plt.savefig(_fig(cfg, "feature_importance.png"))
            plt.close()
            return
        except Exception as exc:
            print(f"[plots] SHAP summary failed ({exc}); using gain importance")

    gain = bundle["gain_importance"].head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(gain.index, gain.values, color=C_PRED)
    ax.set_xlabel("XGBoost gain importance")
    ax.set_title("Feature importance (gain)")
    fig.savefig(_fig(cfg, "feature_importance.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Rate-shock CPR: base vs -100bps
# ---------------------------------------------------------------------------
def plot_rate_shock(cfg, bundle):
    sc = bundle["scenario"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5),
                                   gridspec_kw={"width_ratios": [1, 1.4]})
    # left: overall base vs shock bars
    bars = ax1.bar(["Base", f"{sc['shock_bps']}bps shock"],
                   [sc["base_cpr"] * 100, sc["shock_cpr"] * 100],
                   color=[C_REAL, C_SHOCK])
    for b, v in zip(bars, [sc["base_cpr"], sc["shock_cpr"]]):
        ax1.text(b.get_x() + b.get_width() / 2, v * 100, f"{v*100:.1f}",
                 ha="center", va="bottom")
    ax1.set_ylabel("Portfolio CPR  (annualized, %)")
    ax1.set_title(f"CPR +{sc['delta_cpr']*100:.1f} pts on a {sc['shock_bps']}bps rally")

    # right: S-curve base vs shock
    s = bundle["scurve"]
    ax2.plot(s["mid"], s["pred_cpr"] * 100, "s--", color=C_PRED, label="Base", lw=2)
    if "shock_cpr" in s.columns:
        ax2.plot(s["mid"], s["shock_cpr"] * 100, "^-", color=C_SHOCK,
                 label=f"{sc['shock_bps']}bps shock", lw=2)
    ax2.axvline(0, color=C_GREY, ls=":", lw=1)
    ax2.set_xlabel("Refi incentive (%)")
    ax2.set_ylabel("Predicted CPR (%)")
    ax2.set_title("S-curve shifts up under a rate rally")
    ax2.legend(frameon=False)
    fig.savefig(_fig(cfg, "rate_shock.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Calibration / reliability
# ---------------------------------------------------------------------------
def plot_calibration(cfg, bundle):
    c = bundle["calibration"]
    fig, ax = plt.subplots(figsize=(6, 6))
    lim = max(c["pred"].max(), c["obs"].max()) * 1.1
    ax.plot([0, lim], [0, lim], ":", color=C_GREY, label="Perfect calibration")
    ax.plot(c["pred"], c["obs"], "o-", color=C_REAL, lw=2, label="XGBoost")
    ax.set_xlabel("Mean predicted SMM")
    ax.set_ylabel("Realized prepayment frequency")
    ax.set_title(f"Calibration  (Brier = {bundle['brier']:.4f})")
    ax.legend(frameon=False)
    fig.savefig(_fig(cfg, "calibration.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. EDA extras (optional): monthly prepay rate + incentive distribution
# ---------------------------------------------------------------------------
def plot_eda(cfg):
    fpath = os.path.join(cfg.processed_dir, "features.parquet")
    if not os.path.exists(fpath):
        return
    feat = pd.read_parquet(fpath, columns=["monthly_reporting_period", "y", "incentive"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    m = feat.groupby("monthly_reporting_period")["y"].mean().reset_index()
    m["date"] = pd.to_datetime(m["monthly_reporting_period"].astype(int).astype(str),
                               format="%Y%m")
    ax1.plot(m["date"], m["y"] * 100, color=C_REAL, lw=1.5)
    ax1.set_title("Monthly prepayment rate over time")
    ax1.set_ylabel("Monthly prepay rate (%)"); ax1.set_xlabel("Reporting month")
    ax2.hist(feat["incentive"].clip(-3, 4), bins=60, color=C_PRED, alpha=0.85)
    ax2.axvline(0, color=C_GREY, ls=":")
    ax2.set_title("Refi-incentive distribution")
    ax2.set_xlabel("Incentive (note rate − PMMS, %)"); ax2.set_ylabel("Loan-months")
    fig.autofmt_xdate()
    fig.savefig(_fig(cfg, "eda_overview.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Animated GIF: S-curve lifting as the rate shock sweeps 0 -> gif_max_shock_bps
# ---------------------------------------------------------------------------
def make_gif(cfg, bundle):
    import imageio.v2 as imageio
    frames = bundle["gif_frames"]
    ymax = max(f["curve"]["cpr"].max() for f in frames) * 100 * 1.1
    xmin = min(f["curve"]["mid"].min() for f in frames)
    xmax = max(f["curve"]["mid"].max() for f in frames)

    images = []
    for f in frames:
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=100)
        base = frames[0]["curve"]
        ax.plot(base["mid"], base["cpr"] * 100, "--", color=C_GREY, lw=1.5,
                alpha=0.7, label="Base (0bps)")
        ax.plot(f["curve"]["mid"], f["curve"]["cpr"] * 100, "-", color=C_SHOCK,
                lw=2.5, label=f"Shock {int(round(f['bps']))}bps")
        ax.axvline(0, color=C_GREY, ls=":", lw=1)
        ax.set_xlim(xmin, xmax); ax.set_ylim(0, ymax)
        ax.set_xlabel("Refi incentive (note rate − PMMS, %)")
        ax.set_ylabel("Predicted CPR (%)")
        ax.set_title(f"Rate rally {int(round(f['bps']))}bps  →  "
                     f"portfolio CPR {f['overall_cpr']*100:.1f}%")
        ax.legend(loc="upper left", frameon=False)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)
        images.append(imageio.imread(buf))

    # ping-pong so the loop eases back down; ~2-3s total
    seq = images + images[-2:0:-1]
    out = _fig(cfg, "s_curve_rate_shock.gif")
    imageio.mimsave(out, seq, duration=0.12, loop=0)
    size_mb = os.path.getsize(out) / 1e6
    print(f"[plots] wrote GIF {out} ({size_mb:.2f} MB, {len(seq)} frames)")


# ---------------------------------------------------------------------------
# Interactive Plotly S-curve (rendered inside the notebook)
# ---------------------------------------------------------------------------
def make_interactive_scurve(cfg):
    """Return a Plotly figure with a rate-shock slider over the S-curve."""
    import plotly.graph_objects as go
    bundle = _load_bundle(cfg)
    frames_data = bundle["gif_frames"]

    fig = go.Figure()
    base = frames_data[0]["curve"]
    fig.add_trace(go.Scatter(x=base["mid"], y=base["cpr"] * 100, mode="lines",
                             name="Base (0bps)", line=dict(color=C_GREY, dash="dash")))
    fig.add_trace(go.Scatter(x=frames_data[0]["curve"]["mid"],
                             y=frames_data[0]["curve"]["cpr"] * 100, mode="lines+markers",
                             name="Shock", line=dict(color=C_SHOCK, width=3)))

    steps = []
    plotly_frames = []
    for i, f in enumerate(frames_data):
        plotly_frames.append(go.Frame(
            data=[go.Scatter(x=base["mid"], y=base["cpr"] * 100),
                  go.Scatter(x=f["curve"]["mid"], y=f["curve"]["cpr"] * 100)],
            name=str(i)))
        steps.append(dict(method="animate",
                          args=[[str(i)], dict(mode="immediate",
                                               frame=dict(duration=0, redraw=True))],
                          label=f"{int(round(f['bps']))}"))
    fig.frames = plotly_frames
    fig.update_layout(
        title="Interactive prepayment S-curve — drag the rate-shock slider",
        xaxis_title="Refi incentive (note rate − PMMS, %)",
        yaxis_title="Predicted CPR (%)",
        sliders=[dict(active=0, currentvalue={"prefix": "Rate shock (bps): "},
                      steps=steps)],
        template="plotly_white",
        updatemenus=[dict(type="buttons", showactive=False,
                          buttons=[dict(label="Play", method="animate",
                                        args=[None, dict(frame=dict(duration=120,
                                              redraw=True), fromcurrent=True)])])])
    return fig


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def make_all(cfg):
    _style()
    bundle = _load_bundle(cfg)
    plot_s_curve(cfg, bundle)
    plot_cpr_backtest(cfg, bundle)
    plot_feature_importance(cfg, bundle)
    plot_rate_shock(cfg, bundle)
    plot_calibration(cfg, bundle)
    plot_eda(cfg)
    make_gif(cfg, bundle)
    print(f"[plots] all figures written to {cfg.figures_dir}")
