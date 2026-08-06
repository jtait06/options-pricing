import numpy as np
from scipy.stats import norm
from pricing import d1, black_scholes_call

def delta_call(S, K, T, r, sigma):
    _d1 = d1(S, K, T, r, sigma)
    return norm.cdf(_d1)

def delta_push(S, K, T, r, sigma):
    _delta_call = delta_call(S, K, T, r, sigma)
    return _delta_call - 1

#print(delta_push(100, 100, 0.5, 0.05, 0.2))

def numerical_delta_call(S, K, T, r, sigma, h=0.001):
    #Approximate delta by central difference (bump and reprice).
    return (black_scholes_call(S+h , K, T, r, sigma) - black_scholes_call(S-h , K, T, r, sigma))/ (2*h)

#print(numerical_delta(100,100, 0.5, 0.05, 0.2))
#print(delta_call(100,100, 0.5, 0.05, 0.2))