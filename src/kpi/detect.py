"""Two anomaly detectors (z-score, forecast error) and event-level scoring."""
import numpy as np                                                  # NumPy: arrays and maths
import pandas as pd                                                 # pandas: tables and time series
from . import model as M                                            # our Day 3 model (and its constants)

GAP = 12      # alarms less than 12 steps (1 hour) apart belong to the same detection


# ---------- detector 1: rolling z-score ----------
def zscore(y, window):   # score 1: distance from the recent past
    """How many standard deviations is each value from the recent past (previous `window` values)?"""
    s = pd.Series(y)                                                # turn the array into a pandas series
    past = s.shift(1).rolling(window, min_periods=window // 2)      # for each point: the `window` values BEFORE it
    z = ((s - past.mean()) / past.std()).abs()                      # (value - recent average) / recent spread, ignoring the sign
    return np.nan_to_num(z.to_numpy(), nan=0.0, posinf=1e9)         # empty -> 0; flat history (infinite z) -> a huge finite score


# ---------- detector 2: one-step forecast errors ----------
def one_step_errors(y, cut):   # score 2: how wrong was the 5-minute-ahead forecast?
    """Forecast error of the 5-minute-ahead model at every row.
    Train rows: out-of-sample (3 time blocks, each predicted by a model trained on the other two).
    Test rows: model trained on the train part only."""
    r = np.full(len(y), np.nan)                                     # result array, empty (NaN) at the start
    first = M.START + 1                                             # first row that has a forecast (origin 288 -> row 289)
    blocks = np.array_split(np.arange(first, cut), 3)               # cut the train rows into 3 consecutive blocks
    for held in blocks:                                             # each block takes a turn as the "held-out" block
        t = np.arange(M.START, cut - 1)                             # all possible training origins ...
        t = t[~np.isin(t + 1, held)]                                # ... except those whose answer row is in the held-out block
        r[held] = y[held] - M.fit_rows(y, t, held - 1, 1, **M.PARAMS)   # error = real value - forecast made one step earlier
    test = np.arange(cut, len(y))                                   # all the test rows
    if len(test):                                                   # (a train-only series has no test rows)
        t = np.arange(M.START, cut - 1)                             # all training origins (answers stay inside the train part)
        r[test] = y[test] - M.fit_rows(y, t, test - 1, 1, **M.PARAMS)   # test errors, from a model trained on train only
    return r                                                        # one error per row (NaN for the first day)


def error_score(r, cut):   # turn the errors into scores
    """Absolute error divided by the typical error in the train part."""
    scale = np.nanmean(np.abs(r[:cut]))                             # typical train error (ignoring the empty first day)
    return np.nan_to_num(np.abs(r) / scale, nan=0.0)                # "how many typical errors is this one?"; empty -> 0


# ---------- from scores to detections ----------
def detections(score, times, k, start, stop):   # turn scores into detections
    """Start times of detections in rows [start, stop): alarm if score > k, nearby alarms merged."""
    idx = np.flatnonzero(score[start:stop] > k) + start             # row numbers of all alarm points in the range
    if len(idx) == 0:                                               # no alarms at all
        return []                                                   # then there are no detections
    first_of_group = np.r_[True, np.diff(idx) > GAP]                # True where an alarm starts a new group (> 1 hour after the previous)
    return list(times[idx[first_of_group]])                         # the times of the first alarm of each group


# ---------- event-level scoring ----------
def score_events(det, ev, lo, hi):   # score the detections against the labeled windows
    """Score detections against the windows whose label lies in [lo, hi).
    Returns (table with one row per window, number of false alarms).
    A detection inside any other window is ignored; a detection outside all windows is a false alarm."""
    wins = ev.groupby("window_id").agg(start=("window_start", "first"), end=("window_end", "first"),   # one row per window (the earliest label if it has two)
                                       label=("label_time", "min"))   # one row per window (earliest label if it has two)
    det = pd.Series(pd.to_datetime(det), dtype="datetime64[ns]")    # the detection times as a pandas series
    rows = []                                                       # one result row per scored window
    for _, w in wins[(wins.label >= lo) & (wins.label < hi)].iterrows():   # only windows whose label is in the scored range
        inside = det[(det >= w.start) & (det <= w.end)]             # detections that start inside this window
        rows.append(dict(label=w.label, window_start=w.start, window_end=w.end, detected=len(inside) > 0,   # hit or miss
                         first_detection=inside.min() if len(inside) else pd.NaT,                           # time of the first hit
                         delay_min=(inside.min() - w.label).total_seconds() / 60 if len(inside) else np.nan))   # minutes after the label (negative = before)
    in_any = np.zeros(len(det), dtype=bool)                         # True for detections inside ANY window
    for _, w in wins.iterrows():                                    # loop over all windows (scored or not)
        in_any |= ((det >= w.start) & (det <= w.end)).to_numpy()    # mark detections inside this window
    cols = ["label", "window_start", "window_end", "detected", "first_detection", "delay_min"]   # fixed column names
    return pd.DataFrame(rows, columns=cols), int((~in_any).sum())   # the table, and the number of detections outside all windows


def prf(tp, fp, fn):   # precision, recall and F1
    p = tp / (tp + fp) if tp + fp else 0.0                          # precision: hits / (hits + false alarms)
    r = tp / (tp + fn) if tp + fn else 0.0                          # recall: hits / (hits + misses)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)            # F1: balance of precision and recall


def threshold(score, cut, method, value):   # the alarm limit
    """Alarm threshold. 'global': the number itself. 'per_file': the `value`-quantile of this file's TRAIN scores."""
    if method == "global":                                          # same number for every file
        return value                                                # use it as it is
    return np.quantile(score[M.START:cut], value)                   # otherwise: a quantile of this file's own train scores


def zscore_last(y, window):   # live z-score of the newest value
    """The z-score of the NEWEST value y[-1] against the `window` values before it (same rule as zscore)."""
    past = y[-window - 1:-1]                                        # the `window` values before the newest one
    if len(past) < window // 2:                                     # not enough history yet
        return 0.0                                                  # no score
    gap = abs(y[-1] - past.mean())                                  # distance of the newest value from the recent average
    sd = past.std(ddof=1)                                           # recent spread (same convention as pandas)
    if sd == 0:                                                     # flat history
        return 1e9 if gap > 0 else 0.0                              # any change is a huge score; no change is zero
    return float(gap / sd)                                          # how many standard deviations away
