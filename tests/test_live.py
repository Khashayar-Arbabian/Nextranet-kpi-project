import numpy as np                                                  # NumPy: arrays and maths
import pandas as pd                                                 # pandas: tables

from kpi import config as C, data, detect as D, live as L, model as M   # the modules we are testing

NAME = "ec2_cpu_utilization_ac20cd"                                 # a real file with a clear level shift in the test part


def test_live_zscore_equals_offline_zscore():                       # check 1: the live z-score is the same rule
    y = np.r_[np.random.default_rng(0).normal(size=600), np.zeros(400), np.random.default_rng(1).normal(size=300) * 5]   # noisy, flat, noisy
    y[700] = 3                                                      # one jump inside the flat part
    off = D.zscore(y, 288)                                          # offline scores for every row
    live = np.array([D.zscore_last(y[:t + 1], 288) for t in range(len(y))])   # live scores, one row at a time
    same = np.isclose(off[300:], live[300:], rtol=1e-6, atol=1e-9) | ((off[300:] > 1e6) & (live[300:] > 1e6))   # equal, or both "huge"
    assert same.all()                                               # the live rule gives the same answers


def test_live_forecast_equals_offline_forecast():                   # check 2: kept models give the same forecast as retraining
    df = data.load_series(NAME)                                     # the series
    cut = len(data.split(df)[0])                                    # first test row
    y = df["value"].to_numpy()                                      # the values
    models = M.train_models(y[:cut])                                # train once, keep the models
    t = cut + 100                                                   # some moment in the test part
    live = M.forecast_next(models, y[:t + 1], t)                    # live forecast: only data up to row t
    off = M.fit_predict(y, cut, np.array([t]), **M.PARAMS)[0]       # offline forecast (the Day 3 code)
    assert np.allclose(live, off)                                   # identical


def test_stream_alarms_equal_offline_alarms():                      # check 3: the live detectors fire exactly like the offline ones
    df = data.load_series(NAME)                                     # the series
    cut = len(data.split(df)[0])                                    # first test row
    y = df["value"].to_numpy()                                      # the values
    cal = L.calibrate(NAME)                                         # the live calibration (train only)
    r = D.one_step_errors(y, cut)                                   # offline forecast errors
    off_err = D.error_score(r, cut) > cal["err_thr"]                # offline error alarms
    off_z = D.zscore(y, cal["z_window"]) > cal["z_thr"]             # offline z-score alarms
    stream = L.Stream(cal, y[:cut])                                 # the live stream: it only knows the train part
    n = 150                                                         # compare the first 150 test values
    live = []                                                       # live alarms
    for v in y[cut:cut + n]:                                        # values arrive one by one
        stream.push(v)                                              # a new value
        out = stream.detect(stream.forecast())                      # live forecast and detection
        live.append((out["alarm_err"], out["alarm_z"]))             # the alarms
    live = np.array(live)                                           # as an array
    assert np.array_equal(live[:, 0], off_err[cut:cut + n])         # same error alarms
    assert np.array_equal(live[:, 1], off_z[cut:cut + n])           # same z-score alarms
