"""Black-Scholes-Merton pricing for European options.
 
Extends the original Black-Scholes with a continuous dividend yield q. Setting
q=0 (the default) recovers plain Black-Scholes exactly, so every result
verified before this change still holds.
 
Why dividends matter: a stock paying dividends drops in price on each ex-date.
Holding a call means you do not receive those dividends, so a call is worth
less than it would be on an otherwise identical non-paying stock, and a put is
worth more. The standard treatment replaces S with S*exp(-qT), which is the
value today of the stock stripped of the dividends paid before expiry.
"""
 
import numpy as np
from scipy.stats import norm
 
 
def d1(S, K, T, r, sigma, q=0.0):
    """Compute d1 from the Black-Scholes-Merton formula.
 
    Args:
        S: spot price of the underlying
        K: strike price
        T: time to expiry in YEARS
        r: risk-free rate, as a decimal (0.05 for 5%)
        sigma: volatility, annualised, as a decimal (0.20 for 20%)
        q: continuous dividend yield, as a decimal. Default 0.
    """
    return (np.log(S / K) + (r - q + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
 
 
def d2(S, K, T, r, sigma, q=0.0):
    """Compute d2. Equal to d1 minus one unit of accumulated volatility."""
    return d1(S, K, T, r, sigma, q) - sigma * np.sqrt(T)
 
 
def black_scholes_call(S, K, T, r, sigma, q=0.0):
    """Price a European call.
 
    C = S*exp(-qT)*N(d1) - K*exp(-rT)*N(d2)
 
    Read as benefit minus cost: the stock you might receive (discounted for
    dividends forgone, weighted by delta) minus the strike you might pay
    (discounted for interest, weighted by the risk-neutral probability of
    actually paying it).
    """
    _d1 = d1(S, K, T, r, sigma, q)
    _d2 = d2(S, K, T, r, sigma, q)
    return (S * np.exp(-q * T) * norm.cdf(_d1)
            - K * np.exp(-r * T) * norm.cdf(_d2))
 
 
def black_scholes_put(S, K, T, r, sigma, q=0.0):
    """Price a European put using put-call parity.
 
    With dividends, parity becomes:
        C - P = S*exp(-qT) - K*exp(-rT)
 
    so P = C - S*exp(-qT) + K*exp(-rT).
    """
    return (black_scholes_call(S, K, T, r, sigma, q)
            - S * np.exp(-q * T)
            + K * np.exp(-r * T))
 
 
def black_scholes_put_direct(S, K, T, r, sigma, q=0.0):
    """Price a European put from the formula rather than via parity.
 
    P = K*exp(-rT)*N(-d2) - S*exp(-qT)*N(-d1)
 
    Kept as an independent check on the parity route. It is also better
    conditioned for deep out-of-the-money puts: the parity route subtracts
    numbers of order S to reach an answer near zero, destroying precision.
    """
    _d1 = d1(S, K, T, r, sigma, q)
    _d2 = d2(S, K, T, r, sigma, q)
    return (K * np.exp(-r * T) * norm.cdf(-_d2)
            - S * np.exp(-q * T) * norm.cdf(-_d1))
 
 
if __name__ == "__main__":
    base = (100, 100, 0.5, 0.05, 0.20)
    print(f"No dividends:   call={black_scholes_call(*base):.4f}  "
          f"put={black_scholes_put(*base):.4f}")
    print(f"q = 2%:         call={black_scholes_call(*base, q=0.02):.4f}  "
          f"put={black_scholes_put(*base, q=0.02):.4f}")
