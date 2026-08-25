"""Tests for the analytical Greeks in greeks.py.
 
Strategy: every analytical formula is checked twice — once against a known
value, and once against an independent numerical bump-and-reprice. Two routes
agreeing is much stronger evidence than either alone.
"""
 
import numpy as np
import pytest
 
from greeks import (
    delta_call, delta_put, gamma, vega,
    theta_call, theta_put, rho_call, rho_put,
    numerical_greek, numerical_gamma, _price,
)
 
# The standard test case, verified by hand: call = 6.8887, put = 4.4197
BASE = (100, 100, 0.5, 0.05, 0.20)
 
# A spread of parameter sets for tests that must hold generally, not just at
# one lucky point.
CASES = [
    (100, 100, 0.5, 0.05, 0.20),   # at the money
    (100, 80, 1.0, 0.03, 0.30),    # in the money, longer dated, higher vol
    (100, 130, 0.25, 0.05, 0.15),  # out of the money, short dated, low vol
    (50, 55, 2.0, 0.01, 0.45),     # low spot, long dated, very high vol
    (200, 190, 0.1, 0.06, 0.25),   # high spot, near expiry
]
 
 
# ---------------------------------------------------------------------------
# Known values
# ---------------------------------------------------------------------------
 
def test_known_values():
    """Each Greek matches its hand-checked value at the base case."""
    assert delta_call(*BASE) == pytest.approx(0.5977, abs=1e-4)
    assert delta_put(*BASE) == pytest.approx(-0.4023, abs=1e-4)
    assert gamma(*BASE) == pytest.approx(0.027359, abs=1e-6)
    assert vega(*BASE) == pytest.approx(27.3587, abs=1e-4)
    assert theta_call(*BASE) == pytest.approx(-8.1160, abs=1e-4)
    assert theta_put(*BASE) == pytest.approx(-3.2394, abs=1e-4)
    assert rho_call(*BASE) == pytest.approx(26.4424, abs=1e-4)
    assert rho_put(*BASE) == pytest.approx(-22.3231, abs=1e-4)
 
 
# ---------------------------------------------------------------------------
# Analytical vs numerical
# ---------------------------------------------------------------------------
 
@pytest.mark.parametrize("params", CASES)
def test_delta_matches_numerical(params):
    """Analytical delta agrees with bumping spot and repricing."""
    assert delta_call(*params) == pytest.approx(
        numerical_greek(*params, param="S"), rel=1e-6)
    assert delta_put(*params) == pytest.approx(
        numerical_greek(*params, param="S", option_type="put"), rel=1e-6)
 
 
@pytest.mark.parametrize("params", CASES)
def test_gamma_matches_numerical(params):
    """Analytical gamma agrees with bumping delta."""
    assert gamma(*params) == pytest.approx(
        numerical_gamma(*params), rel=1e-6)
 
 
@pytest.mark.parametrize("params", CASES)
def test_vega_matches_numerical(params):
    """Analytical vega agrees with bumping sigma."""
    assert vega(*params) == pytest.approx(
        numerical_greek(*params, param="sigma"), rel=1e-6)
 
 
@pytest.mark.parametrize("params", CASES)
def test_theta_matches_numerical(params):
    """Analytical theta agrees with bumping T.
 
    Note the minus sign: numerical_greek returns dV/dT, and theta is defined
    as the derivative with respect to time *passing*, i.e. -dV/dT.
    """
    assert theta_call(*params) == pytest.approx(
        -numerical_greek(*params, param="T"), rel=1e-6)
    assert theta_put(*params) == pytest.approx(
        -numerical_greek(*params, param="T", option_type="put"), rel=1e-6)
 
 
@pytest.mark.parametrize("params", CASES)
def test_rho_matches_numerical(params):
    """Analytical rho agrees with bumping r."""
    assert rho_call(*params) == pytest.approx(
        numerical_greek(*params, param="r"), rel=1e-6)
    assert rho_put(*params) == pytest.approx(
        numerical_greek(*params, param="r", option_type="put"), rel=1e-6)
 
 
# ---------------------------------------------------------------------------
# Bounds and signs
# ---------------------------------------------------------------------------
 
@pytest.mark.parametrize("params", CASES)
def test_delta_bounds(params):
    """Call delta lies in (0, 1); put delta in (-1, 0)."""
    assert 0 < delta_call(*params) < 1
    assert -1 < delta_put(*params) < 0
 
 
@pytest.mark.parametrize("params", CASES)
def test_gamma_and_vega_positive(params):
    """Long options always have positive gamma and vega."""
    assert gamma(*params) > 0
    assert vega(*params) > 0
 
 
@pytest.mark.parametrize("params", CASES)
def test_call_theta_negative(params):
    """A long call always decays: theta is negative."""
    assert theta_call(*params) < 0
 
 
@pytest.mark.parametrize("params", CASES)
def test_rho_signs(params):
    """Calls gain from higher rates, puts lose."""
    assert rho_call(*params) > 0
    assert rho_put(*params) < 0
 
 
# ---------------------------------------------------------------------------
# Relationships that follow from put-call parity
# ---------------------------------------------------------------------------
 
@pytest.mark.parametrize("params", CASES)
def test_delta_parity(params):
    """delta_call - delta_put == 1, from differentiating parity wrt S."""
    assert delta_call(*params) - delta_put(*params) == pytest.approx(1.0)
 
 
@pytest.mark.parametrize("params", CASES)
def test_gamma_same_for_call_and_put(params):
    """Gamma is identical for calls and puts.
 
    Parity is linear in S, so its second derivative vanishes.
    """
    assert numerical_gamma(*params, option_type="call") == pytest.approx(
        numerical_gamma(*params, option_type="put"), rel=1e-6)
 
 
@pytest.mark.parametrize("params", CASES)
def test_vega_same_for_call_and_put(params):
    """Vega is identical for calls and puts: parity has no sigma in it."""
    call_vega = numerical_greek(*params, param="sigma", option_type="call")
    put_vega = numerical_greek(*params, param="sigma", option_type="put")
    assert call_vega == pytest.approx(put_vega, rel=1e-6)
 
 
# ---------------------------------------------------------------------------
# Limiting behaviour
# ---------------------------------------------------------------------------
 
def test_deep_itm_and_otm_delta():
    """Delta approaches 1 deep in the money and 0 deep out of it."""
    assert delta_call(200, 100, 0.5, 0.05, 0.20) > 0.99
    assert delta_call(50, 100, 0.5, 0.05, 0.20) < 0.01
    assert delta_put(50, 100, 0.5, 0.05, 0.20) < -0.99
    assert delta_put(200, 100, 0.5, 0.05, 0.20) > -0.01
 
 
def test_gamma_peaks_near_the_money():
    """Gamma is largest at the strike, where the payoff kink lives."""
    atm = gamma(100, 100, 0.5, 0.05, 0.20)
    assert atm > gamma(100, 150, 0.5, 0.05, 0.20)
    assert atm > gamma(100, 60, 0.5, 0.05, 0.20)
 
 
def test_vega_peaks_near_the_money():
    """Vega is largest at the money: that is where extra vol matters most."""
    atm = vega(100, 100, 0.5, 0.05, 0.20)
    assert atm > vega(100, 150, 0.5, 0.05, 0.20)
    assert atm > vega(100, 60, 0.5, 0.05, 0.20)
 
 
def test_gamma_rises_towards_expiry():
    """For an at-the-money option, gamma grows as expiry approaches."""
    assert (gamma(100, 100, 0.05, 0.05, 0.20)
            > gamma(100, 100, 1.0, 0.05, 0.20))
 
 
def test_vega_falls_towards_expiry():
    """Vega shrinks as expiry approaches: less time for vol to act."""
    assert (vega(100, 100, 0.05, 0.05, 0.20)
            < vega(100, 100, 1.0, 0.05, 0.20))
 
 
def test_deep_itm_put_theta_can_be_positive():
    """Put theta is not always negative.
 
    For a deep in-the-money put with high rates, the holder is waiting to
    receive the strike. Each day that passes brings that payment closer, and
    the interest gained outweighs the lost time value.
    """
    assert theta_put(40, 100, 2.0, 0.10, 0.20) > 0
    assert theta_call(40, 100, 2.0, 0.10, 0.20) < 0
 
 
# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------
 
def test_invalid_option_type_raises():
    """A typo'd option type fails loudly rather than silently."""
    with pytest.raises(ValueError):
        _price(*BASE, option_type="straddle")
 
 
def test_invalid_param_raises():
    """Bumping a parameter that does not exist fails loudly."""
    with pytest.raises(ValueError):
        numerical_greek(*BASE, param="volatility")
 
 
# ---------------------------------------------------------------------------
# Dividend yield (q)
# ---------------------------------------------------------------------------
 
DIV_CASES = [
    (100, 100, 0.5, 0.05, 0.20, 0.02),
    (100, 80, 1.0, 0.03, 0.30, 0.05),
    (100, 130, 0.25, 0.05, 0.15, 0.01),
    (50, 55, 2.0, 0.01, 0.45, 0.03),
    (200, 190, 0.1, 0.06, 0.25, 0.015),
]
 
 
def test_q_zero_reproduces_original_values():
    """Regression guard: q=0 must reproduce the pre-dividend results exactly.
 
    This is the test that makes adding q safe. If someone mistypes a sign in
    the dividend terms, the q=0 path should be untouched -- and if it is not,
    this fails loudly.
    """
    assert delta_call(*BASE, q=0.0) == pytest.approx(delta_call(*BASE))
    assert gamma(*BASE, q=0.0) == pytest.approx(0.027359, abs=1e-6)
    assert vega(*BASE, q=0.0) == pytest.approx(27.3587, abs=1e-4)
    assert theta_call(*BASE, q=0.0) == pytest.approx(-8.1160, abs=1e-4)
    assert rho_call(*BASE, q=0.0) == pytest.approx(26.4424, abs=1e-4)
 
 
@pytest.mark.parametrize("params", DIV_CASES)
def test_dividend_greeks_match_numerical(params):
    """Every dividend-adjusted Greek agrees with bumping the relevant input."""
    S, K, T, r, sigma, q = params
    kw = dict(q=q)
 
    assert delta_call(*params) == pytest.approx(
        numerical_greek(S, K, T, r, sigma, param="S", **kw), rel=1e-6)
    assert delta_put(*params) == pytest.approx(
        numerical_greek(S, K, T, r, sigma, param="S", option_type="put", **kw),
        rel=1e-6)
    assert gamma(*params) == pytest.approx(
        numerical_gamma(S, K, T, r, sigma, **kw), rel=1e-6)
    assert vega(*params) == pytest.approx(
        numerical_greek(S, K, T, r, sigma, param="sigma", **kw), rel=1e-6)
    assert theta_call(*params) == pytest.approx(
        -numerical_greek(S, K, T, r, sigma, param="T", **kw), rel=1e-6)
    assert theta_put(*params) == pytest.approx(
        -numerical_greek(S, K, T, r, sigma, param="T", option_type="put", **kw),
        rel=1e-6)
    assert rho_call(*params) == pytest.approx(
        numerical_greek(S, K, T, r, sigma, param="r", **kw), rel=1e-6)
    assert rho_put(*params) == pytest.approx(
        numerical_greek(S, K, T, r, sigma, param="r", option_type="put", **kw),
        rel=1e-6)
 
 
@pytest.mark.parametrize("params", DIV_CASES)
def test_delta_parity_with_dividends(params):
    """With dividends, delta_call - delta_put == exp(-qT), not 1."""
    S, K, T, r, sigma, q = params
    assert delta_call(*params) - delta_put(*params) == pytest.approx(
        np.exp(-q * T))
 
 
def test_dividends_move_prices_the_right_way():
    """Dividends make calls cheaper and puts dearer.
 
    The stock drops on each ex-date. A call holder does not receive the
    dividend but suffers the drop; a put holder benefits from it.
    """
    from pricing import black_scholes_call, black_scholes_put
    assert black_scholes_call(*BASE, q=0.03) < black_scholes_call(*BASE)
    assert black_scholes_put(*BASE, q=0.03) > black_scholes_put(*BASE)
 
 
def test_dividends_shrink_delta():
    """Delta carries an exp(-qT) factor, so dividends shrink it."""
    assert delta_call(*BASE, q=0.03) < delta_call(*BASE)