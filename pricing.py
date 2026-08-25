import numpy as np
from scipy.stats import norm

def d1(S, K, T, r, sigma):
    #compute d1 from Black-Scholes formaula
    d_1 = (np.log(S/K) + (( r + ((sigma)**2)/2 )*( T )))/( sigma * (np.sqrt(T)) )
    return d_1

def d2(S, K, T, r, sigma):
    #compute d2 from Black-Scholes formula and d1 functions
    
    d_2 = d1(S, K, T, r, sigma) - (sigma * np.sqrt(T))
    return d_2

#print( d1(100, 100, 0.5, 0.05, 0.20) )
#print( d2(100, 100, 0.5, 0.05, 0.20) )

def black_scholes_call(S, K, T, r, sigma):
    #Price a European call option using Black-Scholes
    d_1 = (np.log(S/K) + (( r + ((sigma)**2)/2 )*( T )))/( sigma * (np.sqrt(T)) )
    d_2 = d1(S, K, T, r, sigma) - (sigma * np.sqrt(T))

    C = (S * norm.cdf(d_1)) - (K * np.exp(-r * T) * norm.cdf(d_2))

    return C

#print( black_scholes_call(100, 100, 0.5, 0.05, 0.20) )

def black_scholes_put(S, K, T, r, sigma):
    #Price a European put using put-call parity

    P = (black_scholes_call(S, K, T, r, sigma)) - S + (K * np.exp(-r * T))

    return P

#print( black_scholes_put(100, 100, 0.5, 0.05, 0.20) ) 




