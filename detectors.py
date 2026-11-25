"""Anomaly detectors .py
After notebook validation we implement them here.

Convention: each returns a score Series aligned with the input."""

import numpy as np
import pandas as pd

def zscore(x,window, min_std = 0.1):
    #Rolling z-score, only using past values: mean/std over x[t_window : t-1]
    r = x.rolling(window = window)
    m = r.mean().shift(1)
    s = r.std(ddof = 0).shift(1).clip(lower = min_std) #noise floor to avoid div by 0
    return (x-m)/s #z-score

def kalman_random_walk(x, Q, R, P0= 100.0):
    """Random-Walk Kalman filter. Returns NIS = ν²/S per sample
    (higher = more surprising), aligned with x. NIS is computed before the update."""
    
    z = x.to_numpy(dtype = float) # z here is measurement not from zscore!
    n = len(z)
    nis = np.full(n, np.nan)

    #init: first measurement, large uncertainty
    xk = z[0]
    P = P0
    for k in range(1,n):
        #Prediction Step
        x_pred = xk #This implies F=1, H=1 thus simplifies the KF
        P_pred = P + Q

        #Inovation Calc
        S = P_pred + R
        y = z[k] - x_pred #Innovation calc

        #Score
        nis[k] = (y **2)/S

        #Update
        K = P_pred/S
        xk = x_pred + K * y
        P = (1 - K) * P_pred

    return pd.Series(nis, index = x.index)

def iforest_features(x, window = 288):
    """
    Isolation Forest scores each row independently and has no notion of time,
    so we need to give it the time context as features. We only use past data.
    
    inputs: 
        x - raw temperature series
        window = 288 -> lookback used to compute the rolling features"""

    r = x.rolling(window)
    m = r.mean().shift(1)
    s = r.std(ddof = 0).shift(1)

    #Features for each row calculated from past data
    return pd.DataFrame({
        "value": x,
        "roll_mean": m,
        "roll_std": s,
        "diff": x.diff(),# change since previous sample
        "dev": x - m, # deviation from the past mean
    })