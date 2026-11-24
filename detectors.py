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