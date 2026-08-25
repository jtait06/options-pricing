"""Build a synthetic option chain fixture for offline testing.
 
Run `python make_fixture.py` to regenerate data/sample_chain.csv.
 
The fixture mimics the shape of a real Yahoo chain, including the specific
kinds of dirty rows that clean_chain is meant to remove: zero bids, crossed
quotes, penny options, dead contracts with no volume, and far-out strikes.
Prices are generated from the model with a smile applied, so the data is
realistic in structure without being real market data.
 
Having this means the tests never touch the network, which keeps them fast and
stops them failing whenever Yahoo changes something.
"""
 
from pathlib import Path
 
import numpy as np
import pandas as pd
 
from pricing import black_scholes_call, black_scholes_put_direct
 
DATA_DIR = Path(__file__).parent / "data"
 
SPOT = 500.0
T = 60 / 365
RATE = 0.042
DIVIDEND_YIELD = 0.011
ATM_VOL = 0.16
 
 
def smile_vol(strike: float, spot: float = SPOT) -> float:
    """A downward-sloping smile, steeper on the put wing.
 
    Real equity index surfaces skew this way: out-of-the-money puts trade at
    higher implied vols because the market prices crash risk that lognormal
    Black-Scholes does not.
    """
    log_moneyness = np.log(strike / spot)
    return ATM_VOL - 0.35 * log_moneyness + 0.9 * log_moneyness**2
 
 
def build_chain(seed: int = 0) -> pd.DataFrame:
    """Construct a chain with realistic structure and realistic dirt."""
    rng = np.random.default_rng(seed)
    strikes = np.arange(380, 625, 5.0)
 
    rows = []
    for strike in strikes:
        sigma = smile_vol(strike)
        for option_type in ("call", "put"):
            price_fn = (black_scholes_call if option_type == "call"
                        else black_scholes_put_direct)
            fair = price_fn(SPOT, strike, T, RATE, sigma, DIVIDEND_YIELD)
 
            # Spreads widen away from the money and for cheap contracts.
            moneyness_gap = abs(np.log(strike / SPOT))
            half_spread = max(0.01, fair * (0.01 + 2.5 * moneyness_gap**2))
            bid = max(0.0, fair - half_spread)
            ask = fair + half_spread
 
            # Quotes land on the tick.
            bid, ask = round(bid, 2), round(ask, 2)
 
            # Activity thins out away from the money.
            liquidity = np.exp(-25 * moneyness_gap**2)
            volume = int(rng.poisson(2000 * liquidity))
            open_interest = int(rng.poisson(9000 * liquidity))
 
            rows.append({
                "contractSymbol": f"TEST{int(strike)}{option_type[0].upper()}",
                "strike": strike,
                "lastPrice": round(fair * rng.uniform(0.95, 1.05), 2),
                "bid": bid,
                "ask": ask,
                "volume": volume if volume else np.nan,
                "openInterest": open_interest if open_interest else np.nan,
                "impliedVolatility": sigma,
                "inTheMoney": bool(
                    strike < SPOT if option_type == "call" else strike > SPOT),
                "option_type": option_type,
            })
 
    df = pd.DataFrame(rows)
 
    # Inject specific dirty rows the cleaner must catch.
    df.loc[0, "bid"] = 0.0                       # zero bid
    df.loc[1, ["bid", "ask"]] = [np.nan, 1.20]   # missing bid
    df.loc[2, ["bid", "ask"]] = [4.00, 3.50]     # crossed quote
    df.loc[3, ["bid", "ask"]] = [0.01, 0.03]     # penny option
 
    return df
 
 
def main():
    DATA_DIR.mkdir(exist_ok=True)
    df = build_chain()
    path = DATA_DIR / "sample_chain.csv"
    df.to_csv(path, index=False)
 
    context = pd.DataFrame([{
        "ticker": "TEST",
        "spot": SPOT,
        "rate": RATE,
        "dividend_yield": DIVIDEND_YIELD,
        "expiry": "synthetic",
        "T": T,
        "atm_vol": ATM_VOL,
    }])
    context.to_csv(DATA_DIR / "sample_chain_context.csv", index=False)
 
    print(f"wrote {path} ({len(df)} contracts)")
    print(f"wrote {DATA_DIR / 'sample_chain_context.csv'}")
 
 
if __name__ == "__main__":
    main()