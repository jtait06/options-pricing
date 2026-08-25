"""Fetch real option chains and compare market prices to the model.
 
Run `python market_data.py` to pull a chain, clean it, and print a comparison.
 
Data comes from Yahoo Finance via yfinance, which is an unofficial scraper and
does break when Yahoo changes its site. Every fetch here therefore has a
fallback, and the cleaned chain is cached to CSV so that downstream work (and
the tests) never depend on the network.
 
Three judgement calls worth knowing about:
 
1. Market price is the MID of bid and ask, not lastPrice. A last trade can be
   hours stale on an illiquid strike; the quote is live.
 
2. Yahoo ships an impliedVolatility column. We ignore it. Computing implied
   vol ourselves is the point of the next stage, and Yahoo's methodology is
   undocumented.
 
3. Dividends are handled explicitly via q. SPY yields roughly 1%, and
   ignoring that would make every call look overpriced by the model and every
   put underpriced -- a bias easily mistaken for a finding.
"""
 
from __future__ import annotations
 
import datetime as dt
from pathlib import Path
 
import numpy as np
import pandas as pd
 
from pricing import black_scholes_call, black_scholes_put_direct
 
DATA_DIR = Path(__file__).parent / "data"
 
# Used when Yahoo is unreachable or returns nonsense.
FALLBACK_RATE = 0.04
FALLBACK_DIVIDEND_YIELD = 0.01
 
DEFAULT_TICKER = "SPY"
 
 
# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------
 
def _import_yfinance():
    """Import yfinance with a clear message if it is missing."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "yfinance is not installed. Run: pip install yfinance"
        ) from exc
    return yf
 
 
def get_spot(ticker: str) -> float:
    """Latest traded price of the underlying.
 
    Uses recent history rather than .info, which is the flakiest part of
    yfinance and frequently returns empty dicts.
    """
    yf = _import_yfinance()
    history = yf.Ticker(ticker).history(period="5d")
    if history.empty:
        raise RuntimeError(
            f"No price history returned for {ticker!r}. Yahoo may be "
            f"unreachable, or the ticker may be wrong."
        )
    return float(history["Close"].iloc[-1])
 
 
def get_risk_free_rate() -> float:
    """Risk-free rate from the 13-week US Treasury bill (^IRX).
 
    ^IRX is quoted in percent, so 4.25 means 4.25% and must be divided by 100.
    Falls back to a hardcoded value if the fetch fails or the result is
    implausible.
 
    This is an approximation: strictly you want the rate matching each
    option's maturity, not a single 13-week rate. For options under a year the
    difference is small relative to the other errors in this exercise.
    """
    try:
        yf = _import_yfinance()
        history = yf.Ticker("^IRX").history(period="5d")
        if history.empty:
            raise RuntimeError("no data")
        rate = float(history["Close"].iloc[-1]) / 100
    except Exception as exc:
        print(f"  ! could not fetch ^IRX ({exc}); using {FALLBACK_RATE:.2%}")
        return FALLBACK_RATE
 
    if not 0 <= rate <= 0.25:
        print(f"  ! implausible rate {rate:.4f}; using {FALLBACK_RATE:.2%}")
        return FALLBACK_RATE
    return rate
 
 
def get_dividend_yield(ticker: str) -> float:
    """Trailing dividend yield of the underlying, as a decimal.
 
    yfinance has historically returned this field sometimes as a fraction
    (0.012) and sometimes as a percentage (1.2), so the value is sanity
    checked and rescaled if it looks like a percentage.
    """
    try:
        yf = _import_yfinance()
        raw = yf.Ticker(ticker).info.get("dividendYield")
        if raw is None:
            raise RuntimeError("field absent")
        value = float(raw)
    except Exception as exc:
        print(f"  ! could not fetch dividend yield ({exc}); "
              f"using {FALLBACK_DIVIDEND_YIELD:.2%}")
        return FALLBACK_DIVIDEND_YIELD
 
    # A yield above 0.5 is almost certainly a percentage, not a fraction.
    if value > 0.5:
        value /= 100
    if not 0 <= value <= 0.25:
        print(f"  ! implausible dividend yield {value}; "
              f"using {FALLBACK_DIVIDEND_YIELD:.2%}")
        return FALLBACK_DIVIDEND_YIELD
    return value
 
 
def years_to_expiry(expiry: str, now: dt.date | None = None) -> float:
    """Convert an expiry date string to time in years.
 
    Uses calendar days over 365, matching the convention used for theta.
    US options expire at the close on the stated date, so an option expiring
    today still has a few hours of life; that is rounded to a small positive
    floor rather than zero, which would divide by zero in d1.
    """
    now = now or dt.date.today()
    expiry_date = dt.date.fromisoformat(expiry)
    days = (expiry_date - now).days
    return max(days, 0.5) / 365
 
 
def fetch_chain(ticker: str = DEFAULT_TICKER,
                target_days: int = 60,
                verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Fetch the option chain whose expiry is closest to `target_days` away.
 
    Returns the raw chain (calls and puts stacked, with an option_type column)
    and a dict of market context: spot, rate, dividend yield, expiry, T.
 
    One expiry is enough for the model-versus-market comparison and for a
    single volatility smile. Multiple expiries become interesting only when
    fitting a whole surface.
    """
    yf = _import_yfinance()
    tk = yf.Ticker(ticker)
 
    expiries = tk.options
    if not expiries:
        raise RuntimeError(
            f"No expiries returned for {ticker!r}. This usually means "
            f"yfinance's Yahoo scraping has broken, or the ticker has no "
            f"listed options."
        )
 
    today = dt.date.today()
    expiry = min(
        expiries,
        key=lambda e: abs((dt.date.fromisoformat(e) - today).days - target_days),
    )
 
    chain = tk.option_chain(expiry)
    calls = chain.calls.assign(option_type="call")
    puts = chain.puts.assign(option_type="put")
    raw = pd.concat([calls, puts], ignore_index=True)
 
    context = {
        "ticker": ticker,
        "spot": get_spot(ticker),
        "rate": get_risk_free_rate(),
        "dividend_yield": get_dividend_yield(ticker),
        "expiry": expiry,
        "T": years_to_expiry(expiry, today),
        "fetched": dt.datetime.now().isoformat(timespec="seconds"),
    }
 
    if verbose:
        print(f"  fetched {len(raw)} contracts for {ticker} "
              f"expiring {expiry} (T = {context['T']:.4f}y)")
        print(f"  spot={context['spot']:.2f}  r={context['rate']:.2%}  "
              f"q={context['dividend_yield']:.2%}")
 
    return raw, context
 
 
# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
 
def clean_chain(raw: pd.DataFrame,
                spot: float,
                max_relative_spread: float = 0.20,
                min_price: float = 0.05,
                moneyness_range: tuple[float, float] = (0.80, 1.20),
                require_activity: bool = True,
                verbose: bool = True) -> pd.DataFrame:
    """Filter a raw chain down to quotes worth modelling.
 
    Real option chains contain a great deal that is unusable. Each filter here
    removes a specific failure mode:
 
    - Missing or non-positive bid: no one is willing to buy, so there is no
      two-sided market and the mid is meaningless.
    - Ask below bid: crossed quote, always bad data.
    - Wide relative spread: the mid is a guess between two distant numbers, so
      any implied vol derived from it carries a huge error bar.
    - Very low price: a contract quoted at a few cents is dominated by the
      tick size, and its vega is near zero, which makes the implied vol solver
      in the next stage numerically unstable.
    - Far from the money: same vega problem, plus these strikes are where
      quotes are stalest.
    - No volume and no open interest: nobody has traded this contract, so the
      quote may not reflect anything.
 
    Expect a large fraction of the chain to be discarded. That is normal, and
    worth reporting rather than hiding.
    """
    df = raw.copy()
    start = len(df)
    steps = []
 
    def drop(mask, label):
        nonlocal df
        before = len(df)
        df = df[mask].copy()
        steps.append((label, before - len(df)))
 
    for column in ("bid", "ask", "strike"):
        if column not in df.columns:
            raise KeyError(
                f"expected column {column!r} in the option chain; got "
                f"{list(df.columns)}"
            )
 
    drop(df["bid"].notna() & df["ask"].notna(), "missing bid or ask")
    drop(df["bid"] > 0, "zero bid")
    drop(df["ask"] >= df["bid"], "crossed quote")
 
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["spread"] = df["ask"] - df["bid"]
    df["relative_spread"] = df["spread"] / df["mid"]
    df["moneyness"] = spot / df["strike"]
 
    drop(df["mid"] >= min_price, f"mid below {min_price}")
    drop(df["relative_spread"] <= max_relative_spread,
         f"spread wider than {max_relative_spread:.0%}")
    drop(df["moneyness"].between(*moneyness_range),
         f"outside moneyness {moneyness_range}")
 
    if require_activity:
        volume = df.get("volume", pd.Series(0, index=df.index)).fillna(0)
        interest = df.get("openInterest", pd.Series(0, index=df.index)).fillna(0)
        drop((volume > 0) | (interest > 0), "no volume and no open interest")
 
    if verbose:
        print(f"  cleaning {start} contracts:")
        for label, removed in steps:
            if removed:
                print(f"    -{removed:>4}  {label}")
        print(f"  {len(df)} remain ({len(df) / start:.0%} of the chain)")
 
    return df.sort_values(["option_type", "strike"]).reset_index(drop=True)
 
 
def check_arbitrage_bounds(df: pd.DataFrame, spot: float, T: float,
                           r: float, q: float,
                           verbose: bool = True) -> pd.DataFrame:
    """Flag quotes that violate model-free no-arbitrage bounds.
 
    For a European call:   max(S*exp(-qT) - K*exp(-rT), 0)  <=  C  <=  S*exp(-qT)
    For a European put:    max(K*exp(-rT) - S*exp(-qT), 0)  <=  P  <=  K*exp(-rT)
 
    These hold regardless of any model, so a violation means bad data rather
    than a mispriced option. Finding a few is normal on stale quotes; finding
    many suggests the spot, rate or expiry has been fed in wrongly.
    """
    df = df.copy()
    discounted_spot = spot * np.exp(-q * T)
    discounted_strike = df["strike"] * np.exp(-r * T)
 
    is_call = df["option_type"] == "call"
    lower = np.where(is_call,
                     np.maximum(discounted_spot - discounted_strike, 0),
                     np.maximum(discounted_strike - discounted_spot, 0))
    upper = np.where(is_call, discounted_spot, discounted_strike)
 
    df["arb_lower"] = lower
    df["arb_upper"] = upper
    # Small tolerance: quotes are rounded to the tick.
    df["violates_bounds"] = (df["mid"] < lower - 0.01) | (df["mid"] > upper + 0.01)
 
    if verbose:
        n = int(df["violates_bounds"].sum())
        print(f"  {n} contract(s) violate no-arbitrage bounds"
              + (" (inspect these)" if n else ""))
 
    return df
 
 
# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------
 
def add_model_prices(df: pd.DataFrame, spot: float, T: float, r: float,
                     sigma: float, q: float) -> pd.DataFrame:
    """Price every contract with the model at a single assumed volatility.
 
    Using one sigma for every strike is exactly the Black-Scholes assumption,
    and the point of the exercise is to watch it fail. The errors will not be
    random: they are the volatility smile, seen in price space.
 
    Puts are priced by the direct formula rather than parity, which is better
    conditioned when the price is small.
    """
    prices = [
        black_scholes_call(spot, row.strike, T, r, sigma, q)
        if row.option_type == "call"
        else black_scholes_put_direct(spot, row.strike, T, r, sigma, q)
        for row in df.itertuples()
    ]
 
    out = df.copy()
    out["model_price"] = prices
    out["error"] = out["model_price"] - out["mid"]
    out["relative_error"] = out["error"] / out["mid"]
    # Is the gap bigger than the bid-ask spread? If not, the model is inside
    # the noise and the difference is not meaningful.
    out["outside_spread"] = out["error"].abs() > (out["spread"] / 2)
    return out
 
 
# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------
 
def save_chain(df: pd.DataFrame, context: dict,
               directory: Path = DATA_DIR) -> Path:
    """Write a cleaned chain to CSV, with context stored in the filename."""
    directory.mkdir(exist_ok=True)
    stamp = dt.date.today().isoformat()
    path = directory / f"{context['ticker']}_{context['expiry']}_{stamp}.csv"
    df.to_csv(path, index=False)
 
    meta = directory / f"{path.stem}_context.csv"
    pd.DataFrame([context]).to_csv(meta, index=False)
    return path
 
 
def load_chain(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read back a cached chain and its context."""
    path = Path(path)
    df = pd.read_csv(path)
    meta = path.parent / f"{path.stem}_context.csv"
    context = pd.read_csv(meta).iloc[0].to_dict() if meta.exists() else {}
    return df, context
 
 
# ---------------------------------------------------------------------------
 
def main(ticker: str = DEFAULT_TICKER, assumed_sigma: float = 0.20):
    """Fetch, clean, compare, and cache."""
    print(f"Fetching {ticker} option chain...")
    raw, context = fetch_chain(ticker)
 
    spot, r, q, T = (context["spot"], context["rate"],
                     context["dividend_yield"], context["T"])
 
    clean = clean_chain(raw, spot)
    if clean.empty:
        print("  no contracts survived cleaning; try relaxing the filters")
        return
 
    clean = check_arbitrage_bounds(clean, spot, T, r, q)
    compared = add_model_prices(clean, spot, T, r, assumed_sigma, q)
 
    print(f"\nModel vs market at an assumed sigma of {assumed_sigma:.0%}:")
    columns = ["option_type", "strike", "bid", "ask", "mid",
               "model_price", "error", "outside_spread"]
    with pd.option_context("display.width", 120,
                           "display.max_rows", 30,
                           "display.float_format", "{:.3f}".format):
        print(compared[columns].to_string(index=False))
 
    outside = compared["outside_spread"].mean()
    print(f"\n{outside:.0%} of contracts differ from the model by more than "
          f"half the bid-ask spread.")
    print("A single sigma cannot fit every strike. That failure is the "
          "volatility smile, and inverting it is the next stage.")
 
    path = save_chain(compared, context)
    print(f"\ncached to {path}")
 
 
if __name__ == "__main__":
    main()