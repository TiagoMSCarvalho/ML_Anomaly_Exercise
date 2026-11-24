# ML_Anomaly_Exercise — anomaly detection on industrial sensor data

## Problem
An industrial machine has a temperature sensor sampled every 5 minutes. Before the machine
failed, the temperature behaved abnormally. **Can we raise an alert early enough to act,
without flooding engineers with false alarms?**

## Data
Numenta Anomaly Benchmark (NAB), `realKnownCause/machine_temperature_system_failure.csv`:
real data, ~22,700 samples (~2.5 months), with expert-labelled anomaly windows
(`labels.json`). The labels are used **only to evaluate** the detectors, never to train them,
because in a real plant labels are rare.

## Goal
Compare three detectors from three families, evaluate them honestly on unseen data,
and turn the best one into a small service with logging:

| Detector | Family | Idea |
|---|---|---|
| Rolling z-score | Statistical threshold | How far is the value from the last day's mean? |
| Isolation Forest | ML (isolation-based) | How easy is this point to isolate from the rest? |
| Kalman filter + NIS | Predict and compare | How surprising is the measurement given the prediction? |

## Plan
- **Step A — data and first detector:** load and check the data, plot it with the label windows, split by time (first 50% = history, rest = test), build the rolling z-score detector.
- **Step B — three detectors and evaluation:** add Isolation Forest and the Kalman detector; evaluate per event (windows detected, false alarms per week, detection delay) and per point (precision and recall); sweep the thresholds and pick an operating point for each detector, with a reason.
- **Step C — deployment:** wrap the chosen detector in a FastAPI service (`/score`, `/metrics`, `/health`) with a JSON log line per request; package it with Docker; replay the test data through it as if it were live.

## Rules
- Split by **time**, never shuffle. Features use **past data only** (no centred windows).
- Tune everything on history; touch the test set only to report results.
- Accuracy is misleading: a detector that never alarms scores ~90% here. Instead we will use detections, false alarms per week, delay, precision and recall as metrics.

## Data issues
- On 2014-01-07 the clock stepped back one hour (02:00–02:55 repeated: the same 12 timestamps appear twice, with different values). I decided to keep the first occurrence and discard the repeated rows, since it is 12 rows out of 22,695. I also checked that the series is then strictly 5-minute spaced.
- The crash-like drop around 2014-02-03 is not labelled; detectors that flag it are charged a false alarm.

## Results

### Detector 1 — rolling z-score (1-day past window)

![Rolling z-score on history at k = 5.5](figures/zscore_history.png)

- Operating point on history: **k = 5.5** → detects the sharp crash (15–16 Dec) with 0 false alarms/week but misses the slow drift (9–10 Dec).
- Why: the rolling mean follows a slow drift, so z stays around −2. The z-score sees sudden changes, not gradual ones.
- Alerts fire about half a day after the crash window opens (detection delay). This is normal because the temperature first slides down gradually for many hours, and then collapses. Only when the collapse happens does the z-score go below the −5.5 threshold. In the history data this corresponds to 2 hours and 45 minutes.
