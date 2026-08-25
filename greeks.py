"""Analytical Greeks for European options, with numerical verification.
 
All functions take an optional continuous dividend yield q, defaulting to 0,
which recovers the plain Black-Scholes Greeks exactly.
 
Conventions used throughout:
    - Vega and Rho are returned as RAW derivatives (per unit change in sigma
      or r). Divide by 100 to quote "per 1 percentage point", which is how
      traders normally see them.
    - Theta is returned per YEAR and is negative for most long options.
      Divide by 365 for the per-calendar-day figure.
"""
 
import numpy as np
from scipy.stats import norm
 
from pricing import d1, d2, black_scholes_call, black_scholes_put
 
 
# ---------------------------------------------------------------------------
# Analytical Greeks
# ---------------------------------------------------------------------------
 
def delta_call(S, K, T, r, sigma, q=0.0):
    """Rate of change of call price with respect to spot.
 
    delta = exp(-qT) * N(d1). The exp(-qT) factor shrinks delta slightly on a
    dividend-paying stock: you hedge with shares that leak value as dividends.
    """
    return np.exp(-q * T) * norm.cdf(d1(S, K, T, r, sigma, q))
 
 
def delta_put(S, K, T, r, sigma, q=0.0):
    """Rate of change of put price with respect to spot.
 
    Differentiating parity with respect to S now gives
        delta_call - delta_put = exp(-qT)
    rather than 1, because the left-hand side of parity carries the dividend
    discount. With q=0 this reduces to the familiar minus one.
    """
    return delta_call(S, K, T, r, sigma, q) - np.exp(-q * T)
 
 
def gamma(S, K, T, r, sigma, q=0.0):
    """Rate of change of delta with respect to spot (second derivative).
 
    Identical for calls and puts: differentiating parity twice gives zero on
    the right-hand side, since both terms are linear in S.
 
    Note norm.pdf (the bell curve height), not norm.cdf.
    """
    return (np.exp(-q * T) * norm.pdf(d1(S, K, T, r, sigma, q))
            / (S * sigma * np.sqrt(T)))
 
 
def vega(S, K, T, r, sigma, q=0.0):
    """Sensitivity to volatility, per unit change in sigma.
 
    Identical for calls and puts, and always positive. Divide by 100 for the
    conventional "per 1 vol point" quote.
    """
    return (S * np.exp(-q * T) * norm.pdf(d1(S, K, T, r, sigma, q))
            * np.sqrt(T))
 
 
def theta_call(S, K, T, r, sigma, q=0.0):
    """Time decay of a call, per year. Negative for a long position.
 
    Three terms: lost volatility exposure, the shrinking discount on the
    strike, and (with dividends) the shrinking dividend discount on the stock.
    """
    _d1 = d1(S, K, T, r, sigma, q)
    _d2 = d2(S, K, T, r, sigma, q)
    decay = -(S * np.exp(-q * T) * norm.pdf(_d1) * sigma) / (2 * np.sqrt(T))
    rate = -r * K * np.exp(-r * T) * norm.cdf(_d2)
    dividend = q * S * np.exp(-q * T) * norm.cdf(_d1)
    return decay + rate + dividend
 
 
def theta_put(S, K, T, r, sigma, q=0.0):
    """Time decay of a put, per year.
 
    Same first term as the call; the strike and dividend terms flip sign,
    because the put holder receives the strike rather than paying it.
    """
    _d1 = d1(S, K, T, r, sigma, q)
    _d2 = d2(S, K, T, r, sigma, q)
    decay = -(S * np.exp(-q * T) * norm.pdf(_d1) * sigma) / (2 * np.sqrt(T))
    rate = r * K * np.exp(-r * T) * norm.cdf(-_d2)
    dividend = -q * S * np.exp(-q * T) * norm.cdf(-_d1)
    return decay + rate + dividend
 
 
def rho_call(S, K, T, r, sigma, q=0.0):
    """Sensitivity of a call to the risk-free rate, per unit change in r.
 
    Positive: a call defers the purchase, so holding cash instead of stock
    earns more when rates are higher. Unaffected in form by q.
    """
    return K * T * np.exp(-r * T) * norm.cdf(d2(S, K, T, r, sigma, q))
 
 
def rho_put(S, K, T, r, sigma, q=0.0):
    """Sensitivity of a put to the risk-free rate, per unit change in r.
 
    Negative: a put defers a sale, so the cash you are waiting to receive is
    worth less when rates are higher.
    """
    return -K * T * np.exp(-r * T) * norm.cdf(-d2(S, K, T, r, sigma, q))
 
 
# ---------------------------------------------------------------------------
# Numerical verification ("bump and reprice")
# ---------------------------------------------------------------------------
 
def _price(S, K, T, r, sigma, q=0.0, option_type="call"):
    """Dispatch to the call or put pricer."""
    if option_type == "call":
        return black_scholes_call(S, K, T, r, sigma, q)
    if option_type == "put":
        return black_scholes_put(S, K, T, r, sigma, q)
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
 
 
def numerical_greek(S, K, T, r, sigma, param, q=0.0, h=1e-5,
                    option_type="call"):
    """Approximate d(price)/d(param) by central difference.
 
    Reprices the option with `param` nudged up and down by `h`, then takes the
    slope of the line between the two:
 
        (V(x + h) - V(x - h)) / (2h)
 
    Central differences have error O(h^2), versus O(h) for a one-sided
    difference, because the first-order error terms cancel.
 
    `param` is one of "S", "K", "T", "r", "sigma", "q".
 
    Note this returns dV/dT for T, whereas theta is conventionally -dV/dT.
 
    On the choice of h: accuracy is U-shaped in h. Too large and the chord
    misses the tangent because of curvature (error grows as h^2). Too small
    and the two prices become nearly identical, so subtracting them destroys
    significant digits. Empirically h = 1e-5 sits near the minimum here,
    giving relative errors around 1e-8; h = 0.01 gives around 1e-4, and
    h = 1e-10 is worse again.
    """
    args = {"S": S, "K": K, "T": T, "r": r, "sigma": sigma, "q": q}
    if param not in args:
        raise ValueError(f"param must be one of {list(args)}, got {param!r}")
 
    up, down = dict(args), dict(args)
    up[param] += h
    down[param] -= h
 
    return (_price(**up, option_type=option_type)
            - _price(**down, option_type=option_type)) / (2 * h)
 
 
def numerical_gamma(S, K, T, r, sigma, q=0.0, h=1e-5, option_type="call"):
    """Approximate gamma by bumping delta rather than price.
 
    Differentiating the already-analytical delta is better conditioned than
    taking a second difference of price, which subtracts three nearly-equal
    numbers and loses precision.
    """
    delta_fn = delta_call if option_type == "call" else delta_put
    return (delta_fn(S + h, K, T, r, sigma, q)
            - delta_fn(S - h, K, T, r, sigma, q)) / (2 * h)
 
 
def greeks_table(S, K, T, r, sigma, q=0.0):
    """Every Greek at once, in conventional trader units.
 
    Returns a dict of dicts keyed by Greek name, then "call"/"put".
    Convenient for printing or for building a DataFrame.
    """
    return {
        "delta": {"call": delta_call(S, K, T, r, sigma, q),
                  "put": delta_put(S, K, T, r, sigma, q)},
        "gamma": {"call": gamma(S, K, T, r, sigma, q),
                  "put": gamma(S, K, T, r, sigma, q)},
        "vega_per_pct": {"call": vega(S, K, T, r, sigma, q) / 100,
                         "put": vega(S, K, T, r, sigma, q) / 100},
        "theta_per_day": {"call": theta_call(S, K, T, r, sigma, q) / 365,
                          "put": theta_put(S, K, T, r, sigma, q) / 365},
        "rho_per_pct": {"call": rho_call(S, K, T, r, sigma, q) / 100,
                        "put": rho_put(S, K, T, r, sigma, q) / 100},
    }
 
 
if __name__ == "__main__":
    S, K, T, r, sigma = 100, 100, 0.5, 0.05, 0.20
 
    for q in (0.0, 0.02):
        print(f"\nq = {q:.0%}")
        print(f"{'Greek':<16}{'Call':>12}{'Put':>12}")
        print("-" * 40)
        for name, values in greeks_table(S, K, T, r, sigma, q).items():
            print(f"{name:<16}{values['call']:>12.4f}{values['put']:>12.4f}")