import numpy as np                                                  # NumPy: arrays and maths

from kpi import incidents as I                                      # the module we are testing


def run(y, alarms, R=1.0, rule=()):                                 # helper: feed a series and a list of alarm rows through the manager
    m, w, events, warnings = I.IncidentManager(R), I.WarningManager(), [], []   # the two managers and what they report
    for t in range(100, len(y)):                                    # one row at a time
        a = t in alarms                                             # does a detector fire now?
        step = dict(t=t, alarm=a, alarm_err=a, alarm_z=False, value=y[t], prev_forecast=0.0, err_score=50.0, z_score=0.0)   # one step as the workflow would hand it to the manager
        events += [(t, e[0], e[1]["type"], e[1]["severity"], e[2]) for e in m.update(step, y[:t + 1])]   # incident events
        if w.update(t, t in rule, m.open is not None):              # early-warning rule
            warnings.append(t)                                      # a warning goes out
    return m, events, warnings                                      # results


def step_series(n=500, at=200):                                     # a flat series that jumps from 0 to 10 and stays
    return np.r_[np.zeros(at), np.full(n - at, 10.0)] + np.random.default_rng(0).normal(0, 0.05, n)   # flat, then 10 higher, plus a little noise


def test_a_level_shift_is_one_incident_with_one_open_and_one_close():   # check 1
    m, events, _ = run(step_series(), alarms={200, 201, 202})       # three alarms at the step
    kinds = [e[1] for e in events]                                  # what happened, in order
    assert kinds.count("open") == 1 and kinds.count("close") == 1 and len(m.all) == 1   # one incident, one open, one close
    assert events[0][2:4] == ("spike", "Medium")                    # first it looks like a spike (provisional)
    assert ("update", "level shift", "High") == events[1][1:4]      # then it is confirmed as a level shift: severity High


def test_alarms_less_than_an_hour_apart_are_one_incident():         # check 2: no duplicates
    m, events, _ = run(step_series(), alarms={200, 205, 210})       # alarms 5 steps apart
    assert len(m.all) == 1                                          # still one incident


def test_a_recurrence_reopens_the_same_incident_and_flapping_needs_six_quiet_hours():   # check 3: no flapping
    y = step_series(700)                                            # a longer series
    m, events, _ = run(y, alarms={200, 230, 260})                   # an alarm, and two more 2.5 hours apart (it keeps coming back)
    assert len(m.all) == 1 and m.all[0]["recurrences"] == 2         # the same incident came back twice
    updates = [e for e in events if e[1] == "update" and e[4] == "recurred"]   # the "recurred" updates
    assert len(updates) == 1                                        # told only once
    assert m.all[0]["end"] >= 260 + I.REOPEN                        # after the second recurrence it needed 6 quiet hours to close


def test_a_tiny_blip_is_never_announced():                          # check 4: Info = log only
    y = np.random.default_rng(1).normal(0, 0.01, 500)               # a flat series with tiny noise
    y[200] += 0.3                                                   # a tiny blip (0.3 normal ranges)
    m, events, _ = run(y, alarms={200})                             # the detector fires on it
    assert len(m.all) == 1 and events == []                         # an incident is logged but no message is sent


def test_early_warnings_have_a_cooldown_and_stay_quiet_during_incidents():   # check 5
    y = np.zeros(900)                                               # a flat series (no incident will be announced)
    _, _, warnings = run(y, alarms=set(), rule={200, 201, 260, 400, 450})   # rule alarms at 200, 260 (5 h later), 400 (16 h after), 450 (4 h after 400)
    assert warnings == [200, 400]                                   # 260 and 450 are new episodes but within the 6-hour cooldown
    y = step_series()                                               # now with an incident
    _, _, warnings = run(y, alarms={200}, rule={200})               # the rule fires at the same time as the detector
    assert warnings == []                                           # no early warning while an incident is open
