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
Compare three detectors from three families and evaluate them honestly on unseen data:

| Detector | Family | Idea |
|---|---|---|
| Rolling z-score | Statistical threshold | How far is the value from the last day's mean? |
| Isolation Forest | ML (isolation-based) | How easy is this point to isolate from the rest? |
| Kalman filter + NIS | Predict and compare | How surprising is the measurement given the prediction? |

## Plan
- **Step A — data and first detector:** load and check the data, plot it with the label windows, split by time (first 50% = history, rest = test), build the rolling z-score detector.
- **Step B — three detectors and evaluation:** add Isolation Forest and the Kalman detector; evaluate per event (windows detected, false alarms per week, detection delay) and per point (precision and recall); sweep the thresholds and pick an operating point for each detector, with a reason.
- **Step C — deployment (not built, see Next steps):** wrap the chosen detector in a FastAPI service (`/score`, `/metrics`, `/health`) with a JSON log line per request; package it with Docker; replay the test data through it as if it were live.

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
- Detection delay: the first alert fires **2 h 45 min** after the crash window opens. The temperature first slides down gradually for several hours and then collapses; only when the collapse happens does the z-score go below the −5.5 threshold.

### Detector 2 — Isolation Forest

- Past-only features per sample (1-day window, `shift(1)`): `value`, `roll_mean`, `roll_std`, `diff`, `dev` (value − rolling mean).
  Chosen to expose the failure modes seen in the plot: level, volatility, jumps, deviation from recent behaviour.
- `IsolationForest(n_estimators=200, random_state=0)` fitted on history only; score = `-score_samples` (higher = more abnormal).
- Thresholds swept over quantiles of the history scores.
- Operating point on history: **k = 0.646 (98th percentile)** → 2/2 windows, 0 false alarms, delays 16 h 20 min (drift) / 11 h 10 min (crash).
  k = 0.674 gives the same detections and false alarms but ~8 h later → rejected.
- **In-sample caveat:** the forest was fitted on the same history it is evaluated on (both anomalies were in its training data),
  so these numbers are optimistic. The test half is the honest comparison.

### Detector 3 — Kalman filter (random walk) + windowed NIS

- Model: local level (random walk), F = H = 1. Score: NIS = ν²/S, computed before the update.
- Tuning on normal history: r from a calm week (Var(Δz) = q + 2r ≈ 1.0 → r ≤ 0.5).
  Consistency check with **median NIS ≈ 0.455** (median of χ²(1)); the mean is dominated by heavy tails.
- Finding: the **consistent** filter (larger Q) adapts quickly and absorbs the drift; a **stiff** filter
  (Q ≈ 10× smaller) lets the drift accumulate in the innovations.
- Single-sample NIS: χ² thresholds (6.63, 10.8) are far too low on real, heavy-tailed data; thresholds tuned on history.
- **Windowed NIS** (mean over 72 samples = 6 h), the same idea as sliding-window manoeuvre detection in tracking,
  accumulates small persistent innovations.
- Operating point on history: **stiff filter (Q = 0.005, R = 0.252), 6 h windowed NIS, k = 20** → 2/2 windows, 2.57 false alarms/week.
  - Slow drift (9–10 Dec): first alarm **~8 h 50 min before** the labelled window opened (counted conservatively
    as a false alarm, so 1–2 of the 14 false alarms are really early warnings).
  - Crash (15–16 Dec): delay **3 h** after the window opened.
  - k = 30 saves < 1 false alarm/week but delays detection by ~8 h → rejected.
- Windowing reduced false alarms only slightly: the remaining ones are sustained dips, not noise, so with a single
  sensor they can't be told apart from real anomalies. Context signals (load, operating mode) would be needed.

## Comparison

Thresholds were fixed on history, then each detector was run **once** on the test half (`04_comparison.ipynb`).
False alarms are alert events (rising edges) starting outside the label windows; delay is measured from the window opening.

### History (in-sample for thresholds; also for the Isolation Forest fit)

| Detector | Setting | Detected | False alarms (/week) | Delay: drift / crash |
|---|---|---|---|---|
| Rolling z-score | k = 5.5 | 1/2 | 0 (0.00) | missed / 2 h 45 min |
| Rolling z-score | k = 3 | 2/2 | 71 (12.62) | 17 h 15 min / 1 h 40 min |
| Isolation Forest | k = 0.646 | 2/2 | 0 (0.00) | 16 h 20 min / 11 h 10 min |
| Kalman, stiff, 6 h windowed NIS | k = 20 | 2/2 | 14 (2.49) | 0 (alarm before window) / 3 h |

### Test (unseen data, run once)

| Detector | Detected | False alarms (/week) | Merged false alarms* | Delay: noisy low period (27–29 Jan) / long drop (7–9 Feb) |
|---|---|---|---|---|
| Rolling z-score | 1/2 | 6 (1.07) | 5 | missed / 1 d 21 h |
| Isolation Forest | 1/2 | 19 (3.38) | **4** | missed / **1 h 05 min** |
| Kalman, stiff, 6 h windowed NIS | **2/2** | 19 (3.38) | 17 | 0 (alarm 1 h 25 min before window) / 1 d 21 h |

\* Alerts closer than 1 h merged into one event, counted only if the event lies entirely outside the windows.

## Conclusions

1. **No detector wins outright.** They fail differently: the Kalman detector is the only one that catches both test anomalies,
   including the noisy, drift-like degradation; the Isolation Forest catches the deep level drop earliest (1 h after the window opens).
2. **In-sample results did not hold.** The Isolation Forest went from 0 false alarms on history to 19 alert starts on test.
   Most of them are **chattering** around the unlabelled 3 Feb drop: merged into events, it has only 4 false alarms, the fewest of the three.
3. **Smooth ramps defeat adaptive baselines.** On 7–9 Feb the temperature falls from ~92 to ~30 as a smooth ramp; the z-score and the
   Kalman filter adapt to it and only alarm at the recovery jump (~1 d 21 h). Features that see the absolute level (Isolation Forest) catch it.
4. **All three detectors flag the unlabelled 3 Feb drop**, so part of every false-alarm count is an event the labels don't cover.
   The Kalman detector also fired ~7 h before the 7 Feb window opened, at the start of the decline (counted as a false alarm).
5. **With one sensor, sustained normal dips and real anomalies look alike.** Context signals (load, operating mode) would remove many false alarms.

## Next steps

- **Combine complementary detectors** (alarm when the Kalman *or* the Isolation Forest fires) and add **alert merging / hysteresis** before
  anything reaches an engineer.
- Drift features for the Isolation Forest (multi-scale windows, slope over hours) and a **signed CUSUM on the Kalman innovations**.
- Feature ablation; inject synthetic faults (steps, ramps, stuck values) to measure recall beyond four labelled events.
- **Step C (not built):** FastAPI service (`/score`, `/metrics`, `/health`) with a JSON log line per request, Docker image,
  and a replay of the test half through the API; in production: model versioning, alert-rate and score-distribution monitoring, re-fit after maintenance.

## Repository

| File | Content |
|---|---|
| `data.py` | Load and clean the data (duplicate hour, 5-min checks), load label windows, time split |
| `detectors.py` | Rolling z-score, Kalman random-walk NIS, Isolation Forest features |
| `evaluation.py` | Event-level evaluation (detections, false alarms/week, delays) and threshold sweep |
| `01_data_and_zscore.ipynb` | Data checks, label overlay, z-score detector |
| `02_kalman.ipynb` | Kalman tuning (Q, R), single and windowed NIS |
| `03_ifores.ipynb` | Isolation Forest features, fit and sweep |
| `04_comparison.ipynb` | All detectors from a clean start; history check and the single test run |
