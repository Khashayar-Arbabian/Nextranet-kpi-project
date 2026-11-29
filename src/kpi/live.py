"""Live versions of the forecast and the detectors: they process ONE new value at a time and never see the future."""
import numpy as np                                                  # NumPy: arrays and maths
import pandas as pd                                                 # pandas: tables

from . import config as C, data, detect as D, model as M, shape as S    # our config, loader, detectors, model and shape tools


def calibrate(name):                                                # everything the live system learns from the TRAIN part
    """Train the forecast models and set the alarm limits for one file, using the train part only."""
    df = data.load_series(name)                                     # the cleaned series
    cut = len(data.split(df)[0])                                    # number of train rows
    y_train = df["value"].to_numpy()[:cut]                          # the train part (the test part is never used here)
    det = pd.read_csv(C.TABLES / "detector_params.csv")             # the detector settings chosen on Day 1
    det = det[det["method"] == "per_file"].set_index("family")      # the per-file settings: "error" and "zscore"
    rule_p = pd.read_csv(C.TABLES / "warning_params.csv").set_index("method").loc["rule", "value"]   # the early-warning rule from Day 2
    r = D.one_step_errors(y_train, cut)                             # honest forecast errors on the train part (cross-fitted)
    err_train = D.error_score(r, cut)                               # their scores
    window = int(det.loc["zscore", "detector"][1:])                 # the z-score window, e.g. "z288" -> 288
    z_train = D.zscore(y_train, window)                             # the z-scores on the train part
    return dict(name=name, cut=cut, models=M.train_models(y_train),   # the 12 trained forecast models
                err_scale=np.nanmean(np.abs(r[:cut])),              # typical train error (divisor of the error score)
                err_thr=D.threshold(err_train, cut, "per_file", det.loc["error", "value"]),   # alarm limit of the error detector
                z_window=window,                                    # window of the z-score detector
                z_thr=D.threshold(z_train, cut, "per_file", det.loc["zscore", "value"]),      # alarm limit of the z-score detector
                rule_hi=np.quantile(y_train, rule_p),               # early-warning rule: upper limit of the normal range
                rule_lo=np.quantile(y_train, 1 - rule_p),           # early-warning rule: lower limit of the normal range
                R=S.normal_range(y_train))                          # the file's normal range (for the shape features)


class Stream:                                                       # the live state of one KPI
    """Holds the data that has arrived so far. Each new value is pushed in; nothing else is visible."""

    def __init__(self, cal, history):                               # start with the values before the replay begins
        self.cal = cal                                              # the calibration
        self.y = list(history)                                      # all values that have arrived so far
        self.prev = M.forecast_next(cal["models"], np.asarray(self.y), len(self.y) - 1)   # forecast made at the last known value
        self.prev_t = len(self.y) - 1                               # the row it was made at

    def array(self):                                                # the data so far, as an array
        return np.asarray(self.y)                                   # (a copy: callers cannot change our history)

    def push(self, value):                                          # a new value arrives
        self.y.append(float(value))                                 # remember it
        return len(self.y) - 1                                      # its row number: "now"

    def forecast(self):                                             # Task 1: forecast the next hour
        y = self.array()                                            # the data so far
        return M.forecast_next(self.cal["models"], y, len(y) - 1)   # 12 values, 5 to 60 minutes ahead

    def detect(self, fc):                                           # Task 2: detectors and early-warning rule on the newest value
        y, cal = self.array(), self.cal                             # the data so far, the calibration
        t = len(y) - 1                                              # now
        expected = self.prev[0] if t - self.prev_t == 1 else None   # what the model expected for now (5-minute-ahead forecast)
        err = abs(y[t] - expected) / cal["err_scale"] if expected is not None else 0.0   # error score (0 if we have no fresh forecast)
        z = D.zscore_last(y, cal["z_window"])                       # z-score against the previous window
        out = dict(t=t, value=y[t], prev_forecast=expected, forecast=fc,   # everything the next steps need
                   err_score=err, z_score=z,   # the two scores
                   alarm_err=bool(err > cal["err_thr"]), alarm_z=bool(z > cal["z_thr"]),   # the alarms of the two detectors
                   rule_alarm=bool(y[t] > cal["rule_hi"] or y[t] < cal["rule_lo"]))   # early-warning rule: the value is outside its normal range
        out["alarm"] = out["alarm_err"] or out["alarm_z"]           # an alarm if either detector fires
        self.prev, self.prev_t = fc, t                              # remember this forecast for the next step
        return out                                                  # the result for this value
