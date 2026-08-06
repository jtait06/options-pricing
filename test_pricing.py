import pytest
import numpy as np
from pricing import black_scholes_call, black_scholes_put, d1, d2

def test_put_call_known_values():
    S, K, T, r, sigma = 100, 100, 0.5, 0.05, 0.2
    call = black_scholes_call(S, K, T, r, sigma)
    put = black_scholes_put(S, K, T, r, sigma)
    assert call == pytest.approx(6.8887, 1e-4)
    assert put == pytest.approx(4.4197, 1e-4)

def test_put_call_parity():
    S, K, T, r, sigma = 100, 100, 0.5, 0.05, 0.2
    call = black_scholes_call(S, K, T, r, sigma)
    put = black_scholes_put(S, K, T, r, sigma)
    assert call - put == pytest.approx(S - K * np.exp(-r * T))

def test_call_volatility():
    S, K, T, r = 100, 100, 0.5, 0.05
    assert black_scholes_call(S, K, T, r, sigma = 0.4) > black_scholes_call(S, K, T, r, sigma = 0.2)

def test_deep_money_call():
    S, K, T, r, sigma= 200, 100, 0.5, 0.05, 0.2
    call = black_scholes_call(S, K, T, r, sigma)
    assert call == pytest.approx( S - K * np.exp(-r * T)) and call > ( S - K * np.exp(-r * T)) 




