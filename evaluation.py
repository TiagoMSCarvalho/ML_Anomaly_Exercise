"""Event-level evaluation shared by the detectors"""

import pandas as pd

SAMPLES_PER_WEEK = 288*7 # 5-min samples

def in_windows(timestamps, windows):
    #Boolean series: True where the timestamp falls inside any label window
    mask = pd.Series(False, index = timestamps.index)
    for start, end in windows:
        mask |= (timestamps >= start) & (timestamps <= end)
    return mask

def evaluate (alert, timestamps, windows):
    #Score one alert timeline gainst the label windows
    alert = alert.fillna(False).astype(bool)
    inside = in_windows(timestamps, windows)

    detected, delays = [],[]
    for i, (start,end) in enumerate(windows):
        win = (timestamps >= start) & (timestamps <= end)
        hits = timestamps[win & alert]
        if hits.empty:
            delays.append(pd.NaT)
        else:
            detected.append(i)
            # first alert inside window - window start
            delays.append(hits.min() - start)

    #False alarms -> alert events outside the label window
    alert_start = alert & ~alert.shift(1, fill_value=False)
    false_alarms = int((alert_start & ~inside).sum())
    weeks = len(timestamps) / SAMPLES_PER_WEEK

    valid_delays = [d for d in delays if pd.notna(d)]
    return {
        "detections": f"{len(detected)}/{len(windows)}",
        "detected_windows": detected,
        "false_alarms": false_alarms,
        "fa_per_week": round(false_alarms / weeks, 2),
        "median_delay": pd.Series(valid_delays).median() if valid_delays else pd.NaT,
        "delays": delays,
    }

def sweep(score, timestamps, windows, thresholds):
    """Evaluate score > k for every k.
            Convention: 
                higher score mean poorer performance.
                High k more abnormal (pass z.abs() for the z-score
                High NIS for the Kalman detector means a high innovation-""" 

    valid = score.notna()
    rows = []
    for k in thresholds:
        k = round(float(k), 3)
        res = evaluate(score[valid] > k, timestamps[valid], windows)
        rows.append({"k": k, "total_alerts": int((score[valid] > k).sum()), **res})
    return pd.DataFrame(rows).drop(columns="delays")