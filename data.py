#Import Libraries
import pandas as pd
import json

#Data Paths

DATA_PATH = "data/machine_temperature.csv"
LABELS_PATH = "data/labels.json"
LABELS_KEY = "realKnownCause/machine_temperature_system_failure.csv"

def load_data(path = DATA_PATH):
    # Load csv and drop duplicates
    df = pd.read_csv(path, parse_dates = ["timestamp"]) #converts to datetime
    df = df.drop_duplicates(subset = "timestamp", keep = "first").reset_index(drop = True)

    #Sanity Checks from notebook
    assert df(["timestamp"]).is_monotic_increasing
    assert df(["timestamp"].diff().dropna() == pd.Timedelta("5min")).all()

    return df.rename(columns={"timestamp": "Timestamp", "value": "Temperature"})

def load_windows(path = LABELS_PATH, key = LABELS_KEY):
    #Return the labelled anomaly windows as list of (start,end) Timestamps
    with open(path) as f:
        labels = json.load(f)
    return [(pd.to_datetime(s), pd.to_datetime(e)) for s, e in labels[key]]

def time_split(df, frac = 0.5):
    #Time-based split: first part = history, rest = testdata
    split = int(len(df) * frac)
    return df.iloc[:split].copy(), df.iloc[split:].copy()