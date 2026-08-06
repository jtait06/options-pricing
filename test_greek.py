import pytest
import numpy as np
from pricing import black_scholes_call, black_scholes_put, d1, d2
from greeks import delta_call, numerical_delta_call

def test_delta_call_known_value():
    S, K, T, r, sigma = 100, 100, 0.5, 0.05, 0.2
    assert delta_call(S, K, T, r, sigma) == pytest.approx(0.5977, 1e-3)

def test_numerical_delta_call():
    S, K, T, r, sigma = 100, 100, 0.5, 0.05, 0.2
    assert delta_call(S, K, T, r, sigma) == pytest.approx(numerical_delta_call(S, K, T, r, sigma))

def test_delta_bounds():
    for K in [50, 80, 100, 120, 200]:
        d = delta_call(100, K, 0.5, 0.05, 0.2)
        assert 0 < d <1

def test_limiting_delta_call():
    assert delta_call(200, 100, 0.5, 0.05, 0.2) > 0.99
    assert delta_call(50, 100, 0.5, 0.05, 0.2) < 0.01   
