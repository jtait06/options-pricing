"""Figures for the options pricing project.
 
Run `python plots.py` to regenerate every figure into ./figures/.
 
Each function builds one figure and returns the path it wrote to, so the
figures are reproducible rather than hand-made once.
"""
 
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")  # non-interactive backend: write files, do not open windows
 
import matplotlib.pyplot as plt
import numpy as np
 
from pricing import black_scholes_call, black_scholes_put
from greeks import (
    delta_call, delta_put, gamma, vega, theta_call, theta_put,
)
 
# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
 
FIGURES = Path(__file__).parent / "figures"
 
# Base case used throughout, matching the tests: K=100, six months to expiry,
# 5% rates, 20% vol.
K, T, R, SIGMA = 100, 0.5, 0.05, 0.20
 
CALL_COLOUR = "#1f77b4"
PUT_COLOUR = "#d62728"
ACCENT = "#2ca02c"
 
 
def _style():
    """Apply consistent styling to every figure."""
    plt.rcParams.update({
        "figure.figsize": (9, 5.5),
        "figure.dpi": 130,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "font.size": 10,
    })
 
 
def _spot_range(low=50, high=150, n=400):
    """A range of spot prices to plot against.
 
    Avoids S=0, where log(S/K) is undefined.
    """
    return np.linspace(low, high, n)
 
 
def _evaluate(func, spots, T=T, sigma=SIGMA):
    """Evaluate a pricing or Greek function across a range of spot prices.
 
    Written as a loop rather than passing the array straight in, so that it
    works even for functions that are not vectorised.
    """
    return np.array([func(S, K, T, R, sigma) for S in spots])
 
 
def _save(fig, name):
    """Save a figure into ./figures/ and return the path."""
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
 
 
# ---------------------------------------------------------------------------
# Figure 1 — payoff at expiry vs value today
# ---------------------------------------------------------------------------
 
def plot_payoffs():
    """Payoff at expiry against value today, for a call and a put.
 
    The gap between the two curves is time value: what you pay for the chance
    that the stock moves further before expiry. It is widest at the money,
    where the outcome is least certain.
    """
    spots = _spot_range()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
 
    for ax, colour, payoff, value, label in [
        (axes[0], CALL_COLOUR, np.maximum(spots - K, 0),
         _evaluate(black_scholes_call, spots), "Call"),
        (axes[1], PUT_COLOUR, np.maximum(K - spots, 0),
         _evaluate(black_scholes_put, spots), "Put"),
    ]:
        ax.plot(spots, payoff, color="black", linestyle="--",
                linewidth=1.5, label="Payoff at expiry")
        ax.plot(spots, value, color=colour,
                label=f"Value today (T={T}y)")
        ax.fill_between(spots, payoff, value, color=colour, alpha=0.15,
                        label="Time value")
        ax.axvline(K, color="grey", linewidth=1, alpha=0.6)
        ax.set_title(f"{label}: payoff vs value today")
        ax.set_xlabel("Spot price S")
        ax.set_ylabel("Option value")
        ax.legend(loc="upper left" if label == "Call" else "upper right")
 
    # A deep in-the-money European put is worth LESS than its intrinsic
    # value, because the holder must wait until expiry to receive the strike.
    # This is exactly why an American put, which can be exercised early, is
    # worth strictly more than its European equivalent.
    axes[1].annotate(
        "Below intrinsic:\nstrike received only at expiry",
        xy=(57, 43), xytext=(72, 30),
        fontsize=9, color="dimgrey",
        arrowprops=dict(arrowstyle="->", color="dimgrey", lw=1),
    )
 
    fig.suptitle(
        f"European options (K={K}, r={R}, sigma={SIGMA})",
        fontsize=12, y=1.02,
    )
    return _save(fig, "01_payoffs")
 
 
# ---------------------------------------------------------------------------
# Figure 2 — delta vs spot, across maturities
# ---------------------------------------------------------------------------
 
def plot_delta():
    """Delta against spot for several maturities.
 
    Delta is the hedge ratio: how many shares replicate the option. As expiry
    approaches the curve sharpens towards a step function, because the option
    becomes either certainly exercised or certainly worthless.
    """
    spots = _spot_range()
    maturities = [1.0, 0.5, 0.25, 0.05]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
 
    for ax, func, colour, label in [
        (axes[0], delta_call, CALL_COLOUR, "Call"),
        (axes[1], delta_put, PUT_COLOUR, "Put"),
    ]:
        for i, t in enumerate(maturities):
            ax.plot(spots, _evaluate(func, spots, T=t), color=colour,
                    alpha=0.35 + 0.65 * i / (len(maturities) - 1),
                    label=f"T = {t}y")
        ax.axvline(K, color="grey", linewidth=1, alpha=0.6)
        ax.axhline(0.5 if label == "Call" else -0.5, color="grey",
                   linewidth=1, alpha=0.4, linestyle=":")
        ax.set_title(f"{label} delta vs spot")
        ax.set_xlabel("Spot price S")
        ax.set_ylabel("Delta")
        ax.legend()
 
    fig.suptitle("Delta sharpens towards a step function near expiry",
                 fontsize=12, y=1.02)
    return _save(fig, "02_delta")
 
 
# ---------------------------------------------------------------------------
# Figure 3 — gamma vs spot, across maturities
# ---------------------------------------------------------------------------
 
def plot_gamma():
    """Gamma against spot for several maturities.
 
    Gamma is curvature, and curvature lives at the kink in the payoff, so it
    peaks at the strike. Near expiry the peak becomes very tall and narrow:
    that is why hedging a near-expiry at-the-money option is expensive.
    """
    spots = _spot_range()
    maturities = [1.0, 0.5, 0.25, 0.05]
    fig, ax = plt.subplots()
 
    for i, t in enumerate(maturities):
        ax.plot(spots, _evaluate(gamma, spots, T=t), color=ACCENT,
                alpha=0.35 + 0.65 * i / (len(maturities) - 1),
                label=f"T = {t}y")
 
    ax.axvline(K, color="grey", linewidth=1, alpha=0.6)
    ax.set_title("Gamma peaks at the strike and spikes near expiry")
    ax.set_xlabel("Spot price S")
    ax.set_ylabel("Gamma")
    ax.legend()
    return _save(fig, "03_gamma")
 
 
# ---------------------------------------------------------------------------
# Figure 4 — all four Greeks vs spot
# ---------------------------------------------------------------------------
 
def plot_greeks_grid():
    """Delta, gamma, vega and theta against spot, on one page.
 
    Vega and theta are scaled to their conventional quotes: vega per one
    percentage point of volatility, theta per calendar day.
    """
    spots = _spot_range()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
 
    # Delta
    ax = axes[0, 0]
    ax.plot(spots, _evaluate(delta_call, spots), color=CALL_COLOUR,
            label="Call")
    ax.plot(spots, _evaluate(delta_put, spots), color=PUT_COLOUR, label="Put")
    ax.axhline(0, color="grey", linewidth=1, alpha=0.5)
    ax.set_title("Delta")
    ax.set_ylabel("dV/dS")
    ax.legend()
 
    # Gamma
    ax = axes[0, 1]
    ax.plot(spots, _evaluate(gamma, spots), color=ACCENT,
            label="Call and put")
    ax.set_title("Gamma")
    ax.set_ylabel("d2V/dS2")
    ax.legend()
 
    # Vega, per 1 percentage point
    ax = axes[1, 0]
    ax.plot(spots, _evaluate(vega, spots) / 100, color=ACCENT,
            label="Call and put")
    ax.set_title("Vega (per 1% vol)")
    ax.set_ylabel("dV/dsigma / 100")
    ax.legend()
 
    # Theta, per calendar day
    ax = axes[1, 1]
    ax.plot(spots, _evaluate(theta_call, spots) / 365, color=CALL_COLOUR,
            label="Call")
    ax.plot(spots, _evaluate(theta_put, spots) / 365, color=PUT_COLOUR,
            label="Put")
    ax.axhline(0, color="grey", linewidth=1, alpha=0.5)
    ax.set_title("Theta (per calendar day)")
    ax.set_ylabel("-dV/dT / 365")
    # Deep in-the-money put theta is positive: each day brings the strike
    # payment closer, and that interest outweighs the lost time value.
    ax.annotate("Put theta > 0\nwhen deep ITM", xy=(58, 0.0134),
                xytext=(62, 0.006), fontsize=8, color="dimgrey",
                arrowprops=dict(arrowstyle="->", color="dimgrey", lw=0.8))
    ax.legend()
 
    for ax in axes.flat:
        ax.axvline(K, color="grey", linewidth=1, alpha=0.6)
        ax.set_xlabel("Spot price S")
 
    fig.suptitle(
        f"The Greeks vs spot (K={K}, T={T}y, r={R}, sigma={SIGMA})",
        fontsize=13, fontweight="bold", y=0.995,
    )
    fig.tight_layout()
    return _save(fig, "04_greeks_grid")
 
 
# ---------------------------------------------------------------------------
# Figure 5 — theta vs time to expiry
# ---------------------------------------------------------------------------
 
def plot_theta_decay():
    """Time decay against time remaining, for three moneyness levels.
 
    Time runs right to left, so the curve is read in the direction expiry
    approaches. An at-the-money option decays slowly at first and then very
    fast in its final weeks; away from the money there is less time value to
    lose, so the effect is muted.
    """
    times = np.linspace(1.0, 0.01, 300)
    fig, ax = plt.subplots()
 
    for spot, style, label in [
        (100, "-", "At the money (S=100)"),
        (110, "--", "In the money (S=110)"),
        (90, ":", "Out of the money (S=90)"),
    ]:
        thetas = np.array([theta_call(spot, K, t, R, SIGMA) / 365
                           for t in times])
        ax.plot(times, thetas, linestyle=style, color=CALL_COLOUR,
                label=label)
 
    ax.invert_xaxis()  # expiry on the right
    ax.axhline(0, color="grey", linewidth=1, alpha=0.5)
    ax.set_title("Call theta accelerates as expiry approaches")
    ax.set_xlabel("Time to expiry (years) — expiry on the right")
    ax.set_ylabel("Theta (per calendar day)")
    ax.legend()
    return _save(fig, "05_theta_decay")
 
 
# ---------------------------------------------------------------------------
 
ALL_FIGURES = [
    plot_payoffs,
    plot_delta,
    plot_gamma,
    plot_greeks_grid,
    plot_theta_decay,
]
 
 
def main():
    """Regenerate every figure."""
    _style()
    for func in ALL_FIGURES:
        path = func()
        print(f"wrote {path}")
 
 
if __name__ == "__main__":
    main()