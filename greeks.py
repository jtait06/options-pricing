#Analytical Greeks for European options, with numerical verification.
 
#Conventions used throughout:
#    - Vega and Rho are returned as RAW derivatives (per unit change in sigma
#      or r). Divide by 100 to quote "per 1 percentage point", which is how
#      traders normally see them.
#    - Theta is returned per YEAR and is negative for long options.
#      Divide by 365 for the per-calendar-day figure.
 
import numpy as np
from scipy.stats import norm
 
from pricing import d1, d2, black_scholes_call, black_scholes_put

 
# Analytical Greeks
 
def delta_call(S, K, T, r, sigma):
    # Rate of change of call price with respect to spot. In (0, 1)
    return norm.cdf(d1(S, K, T, r, sigma))
 
 
def delta_put(S, K, T, r, sigma):
    # Rate of change of put price with respect to spot. In (-1, 0) 
    # Follows from differentiating put-call parity with respect to S:
    # C - P = S - K*exp(-rT)  =>  delta_call - delta_put = 1.
    
    return delta_call(S, K, T, r, sigma) - 1
 
 
def gamma(S, K, T, r, sigma):
    # Rate of change of delta with respect to spot (second derivative).
    # Identical for calls and puts: differentiating parity twice gives zero on
    # the right-hand side, since S - K*exp(-rT) is linear in S.
    # Note norm.pdf (the bell curve height), not norm.cdf.

    return norm.pdf(d1(S, K, T, r, sigma)) / (S * sigma * np.sqrt(T))
 
 
def vega(S, K, T, r, sigma):
    # Sensitivity to volatility, per unit change in sigma.
 
    # Identical for calls and puts, and always positive. Divide by 100 for the
    # conventional "per 1 vol point" quote.
    
    return S * norm.pdf(d1(S, K, T, r, sigma)) * np.sqrt(T)
 
 
def theta_call(S, K, T, r, sigma):
    # Time decay of a call, per year. Negative for a long position.
 
    # Two terms: the first is lost volatility exposure (less time for the stock
    # to travel), the second is the shrinking discount on the strike.

    _d1 = d1(S, K, T, r, sigma)
    _d2 = d2(S, K, T, r, sigma)
    term1 = -S * norm.pdf(_d1) * sigma / (2 * np.sqrt(T))
    term2 = -r * K * np.exp(-r * T) * norm.cdf(_d2)
    return term1 + term2
 
 
def theta_put(S, K, T, r, sigma):
    # Time decay of a put, per year.
 
    # Same first term as the call; the strike term flips sign because the put
    # holder receives the strike rather than paying it.
    
    _d1 = d1(S, K, T, r, sigma)
    _d2 = d2(S, K, T, r, sigma)
    term1 = -S * norm.pdf(_d1) * sigma / (2 * np.sqrt(T))
    term2 = r * K * np.exp(-r * T) * norm.cdf(-_d2)
    return term1 + term2
 
 
def rho_call(S, K, T, r, sigma):
    # Sensitivity of a call to the risk-free rate, per unit change in r.
 
    # Positive: a call defers the purchase, so holding cash instead of stock
    # earns more when rates are higher.
    
    return K * T * np.exp(-r * T) * norm.cdf(d2(S, K, T, r, sigma))
 
 
def rho_put(S, K, T, r, sigma):
    # Sensitivity of a put to the risk-free rate, per unit change in r.
 
    # Negative: a put defers a sale, so the cash you are waiting to receive is
    # worth less when rates are higher.
    
    return -K * T * np.exp(-r * T) * norm.cdf(-d2(S, K, T, r, sigma))
 



# Numerical verification ("bump and reprice")
 
def _price(S, K, T, r, sigma, option_type="call"):
    # Dispatch to the call or put pricer
    if option_type == "call":
        return black_scholes_call(S, K, T, r, sigma)
    if option_type == "put":
        return black_scholes_put(S, K, T, r, sigma)
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
 
 
def numerical_greek(S, K, T, r, sigma, param, h=1e-5, option_type="call"):
    """Approximate d(price)/d(param) by central difference.
 
    Reprices the option with `param` nudged up and down by `h`, then takes the
    slope of the line between the two:
 
        (V(x + h) - V(x - h)) / (2h)
 
    Central differences have error O(h^2), versus O(h) for a one-sided
    difference, because the first-order error terms cancel.
 
    `param` is one of "S", "K", "T", "r", "sigma".
 
    Note this returns dV/dT for T, whereas theta is conventionally -dV/dT.
 
    On the choice of h: accuracy is U-shaped in h. Too large and the chord
    misses the tangent because of curvature (error grows as h^2). Too small
    and the two prices become nearly identical, so subtracting them destroys
    significant digits. Empirically h = 1e-5 sits near the minimum here,
    giving relative errors around 1e-8 across a range of inputs; h = 0.01
    gives around 1e-4, and h = 1e-10 is worse again.
    """
    
    args = {"S": S, "K": K, "T": T, "r": r, "sigma": sigma}
    if param not in args:
        raise ValueError(f"param must be one of {list(args)}, got {param!r}")
 
    up, down = dict(args), dict(args)
    up[param] += h
    down[param] -= h
 
    return (_price(**up, option_type=option_type)
            - _price(**down, option_type=option_type)) / (2 * h)
 
 
def numerical_gamma(S, K, T, r, sigma, h=1e-5, option_type="call"):
    """Approximate gamma by bumping delta rather than price.
 
    Differentiating the already-analytical delta is better conditioned than
    taking a second difference of price, which subtracts three nearly-equal
    numbers and loses precision.
    """
    delta_fn = delta_call if option_type == "call" else delta_put
    return (delta_fn(S + h, K, T, r, sigma)
            - delta_fn(S - h, K, T, r, sigma)) / (2 * h)
 
 
if __name__ == "__main__":
    S, K, T, r, sigma = 100, 100, 0.5, 0.05, 0.20
 
    print(f"{'Greek':<16}{'Call':>12}{'Put':>12}")
    print("-" * 40)
    print(f"{'Delta':<16}{delta_call(S, K, T, r, sigma):>12.4f}"
          f"{delta_put(S, K, T, r, sigma):>12.4f}")
    print(f"{'Gamma':<16}{gamma(S, K, T, r, sigma):>12.4f}"
          f"{gamma(S, K, T, r, sigma):>12.4f}")
    print(f"{'Vega (per 1%)':<16}{vega(S, K, T, r, sigma) / 100:>12.4f}"
          f"{vega(S, K, T, r, sigma) / 100:>12.4f}")
    print(f"{'Theta (per day)':<16}{theta_call(S, K, T, r, sigma) / 365:>12.4f}"
          f"{theta_put(S, K, T, r, sigma) / 365:>12.4f}")
    print(f"{'Rho (per 1%)':<16}{rho_call(S, K, T, r, sigma) / 100:>12.4f}"
          f"{rho_put(S, K, T, r, sigma) / 100:>12.4f}")