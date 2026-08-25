"""Tests for market_data.py.
 
Everything here runs against the synthetic fixture in data/, never the
network. Tests that need the internet are slow, fail when the site changes,
and fail on a plane. The fetching functions are therefore not tested directly;
what is tested is all the logic that runs after the data arrives, which is
where the bugs actually live.
"""
 
import datetime as dt
from pathlib import Path
 
import numpy as np
import pandas as pd
import pytest
 
from market_data import (
    clean_chain, check_arbitrage_bounds, add_model_prices,
    years_to_expiry, save_chain, load_chain,
)
 
DATA = Path(__file__).parent / "data"
 
 
@pytest.fixture(scope="module")
def raw_chain():
    """The synthetic chain. Regenerate with `python make_fixture.py`."""
    path = DATA / "sample_chain.csv"
    if not path.exists():
        pytest.skip("fixture missing; run `python make_fixture.py`")
    return pd.read_csv(path)
 
 
@pytest.fixture(scope="module")
def context():
    return pd.read_csv(DATA / "sample_chain_context.csv").iloc[0].to_dict()
 
 
@pytest.fixture(scope="module")
def clean(raw_chain, context):
    return clean_chain(raw_chain, context["spot"], verbose=False)
 
 
# ---------------------------------------------------------------------------
# Time to expiry
# ---------------------------------------------------------------------------
 
def test_years_to_expiry_basic():
    """Thirty days out is roughly 30/365 of a year."""
    today = dt.date(2026, 1, 1)
    assert years_to_expiry("2026-01-31", today) == pytest.approx(30 / 365)
 
 
def test_years_to_expiry_never_zero():
    """An option expiring today must not give T=0, which divides by zero in d1."""
    today = dt.date(2026, 1, 1)
    assert years_to_expiry("2026-01-01", today) > 0
    # Past dates are floored too rather than going negative.
    assert years_to_expiry("2025-12-25", today) > 0
 
 
# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
 
def test_cleaning_removes_rows(raw_chain, clean):
    """Cleaning is doing something, but not everything."""
    assert 0 < len(clean) < len(raw_chain)
 
 
def test_no_bad_quotes_survive(clean):
    """Every surviving quote is two-sided, uncrossed, and priced above a penny."""
    assert clean["bid"].notna().all()
    assert clean["ask"].notna().all()
    assert (clean["bid"] > 0).all()
    assert (clean["ask"] >= clean["bid"]).all()
    assert (clean["mid"] >= 0.05).all()
 
 
def test_mid_lies_between_bid_and_ask(clean):
    """The mid must actually be the midpoint."""
    assert (clean["mid"] >= clean["bid"]).all()
    assert (clean["mid"] <= clean["ask"]).all()
    assert clean["mid"].equals((clean["bid"] + clean["ask"]) / 2)
 
 
def test_spread_filter_respected(clean):
    """No surviving contract has a spread wider than the threshold."""
    assert (clean["relative_spread"] <= 0.20 + 1e-9).all()
 
 
def test_moneyness_filter_respected(clean):
    """Far-out strikes are dropped: their vega is near zero."""
    assert clean["moneyness"].between(0.80, 1.20).all()
 
 
def test_dead_contracts_removed(clean):
    """Nothing survives with neither volume nor open interest."""
    volume = clean["volume"].fillna(0)
    interest = clean["openInterest"].fillna(0)
    assert ((volume > 0) | (interest > 0)).all()
 
 
def test_cleaning_is_idempotent(clean, context):
    """Cleaning an already-clean chain changes nothing.
 
    A filter that keeps removing rows on repeated application usually has a
    comparison the wrong way round.
    """
    again = clean_chain(clean, context["spot"], verbose=False)
    assert len(again) == len(clean)
 
 
def test_missing_column_raises(context):
    """A chain without the expected columns fails loudly, not silently."""
    with pytest.raises(KeyError):
        clean_chain(pd.DataFrame({"nonsense": [1, 2]}), context["spot"],
                    verbose=False)
 
 
def test_relaxing_filters_keeps_more(raw_chain, context, clean):
    """Loosening the thresholds must not remove more contracts."""
    loose = clean_chain(raw_chain, context["spot"], max_relative_spread=0.90,
                        min_price=0.0, moneyness_range=(0.5, 2.0),
                        require_activity=False, verbose=False)
    assert len(loose) > len(clean)
 
 
# ---------------------------------------------------------------------------
# Arbitrage bounds
# ---------------------------------------------------------------------------
 
def test_clean_fixture_has_no_arbitrage_violations(clean, context):
    """The fixture is generated from the model, so it must respect the bounds.
 
    On real data a few violations are normal; many mean the spot, rate or
    expiry has been passed in wrongly.
    """
    checked = check_arbitrage_bounds(clean, context["spot"], context["T"],
                                     context["rate"],
                                     context["dividend_yield"], verbose=False)
    assert not checked["violates_bounds"].any()
 
 
def test_arbitrage_bounds_catch_a_bad_quote(clean, context):
    """A deliberately impossible price is flagged."""
    broken = clean.copy()
    # A call cannot be worth more than the stock.
    broken.loc[broken.index[0], "mid"] = context["spot"] * 2
 
    checked = check_arbitrage_bounds(broken, context["spot"], context["T"],
                                     context["rate"],
                                     context["dividend_yield"], verbose=False)
    assert checked["violates_bounds"].iloc[0]
 
 
def test_call_bounds_are_ordered(clean, context):
    """Lower bound below upper bound, for every contract."""
    checked = check_arbitrage_bounds(clean, context["spot"], context["T"],
                                     context["rate"],
                                     context["dividend_yield"], verbose=False)
    assert (checked["arb_lower"] <= checked["arb_upper"]).all()
 
 
# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------
 
@pytest.fixture(scope="module")
def compared(clean, context):
    return add_model_prices(clean, context["spot"], context["T"],
                            context["rate"], context["atm_vol"],
                            context["dividend_yield"])
 
 
def test_model_prices_are_positive(compared):
    """No contract should price below zero."""
    assert (compared["model_price"] > 0).all()
 
 
def test_error_is_model_minus_market(compared):
    """The error column means what it says."""
    assert compared["error"].equals(
        compared["model_price"] - compared["mid"])
 
 
def test_atm_contracts_fit_best(compared, context):
    """A single sigma fits near the money and fails in the wings.
 
    The fixture is built with an at-the-money vol equal to atm_vol and a
    smile away from it, so pricing everything at atm_vol should be nearly
    exact at the money and progressively wrong further out. This is the whole
    point of the exercise, encoded as a test.
    """
    spot = context["spot"]
    distance = (compared["strike"] - spot).abs()
    near = compared[distance <= 10]["relative_error"].abs().mean()
    far = compared[distance >= 50]["relative_error"].abs().mean()
    assert near < far
 
 
def test_flat_vol_cannot_fit_the_whole_chain(compared):
    """Some contracts must sit outside the bid-ask spread.
 
    If a single volatility fitted everything, there would be no smile and no
    reason for the next stage of the project.
    """
    assert compared["outside_spread"].any()
 
 
# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------
 
def test_save_and_load_roundtrip(compared, context, tmp_path):
    """A cached chain reads back identically."""
    ctx = dict(context, ticker="TEST", expiry="2026-01-01")
    path = save_chain(compared, ctx, directory=tmp_path)
 
    assert path.exists()
    reloaded, reloaded_context = load_chain(path)
 
    assert len(reloaded) == len(compared)
    assert reloaded["strike"].tolist() == compared["strike"].tolist()
    assert np.allclose(reloaded["mid"], compared["mid"])
    assert reloaded_context["ticker"] == "TEST"