"""The workflow: replay -> forecast -> detect -> incident -> notify, with failure alerts."""
import json                                                         # write the workflow export
import time                                                         # pace the replay
from pathlib import Path                                            # file paths

import pandas as pd                                                 # pandas: tables and timestamps

from . import config as C, data, incidents as I, live as L, notify as N   # our building blocks

FAIL_EVERY = 12     # at most one failure message per step per 12 values (1 simulated hour)
NODES = [                                                           # the workflow, as data (this list is what gets exported)
    dict(id="replay", description="stream the next 5-minute value of the test period (one value per interval)"),   # node: the source
    dict(id="forecast", description="Task 1: forecast the next 12 values (1 hour) with the trained models"),   # node: Task 1
    dict(id="detect", description="Task 2.1 and 2.3: z-score and forecast-error detectors, early-warning rule"),   # node: Task 2.1 and 2.3
    dict(id="incident", description="Task 2.2 and dedupe: categorize, open / update / close one incident per problem"),   # node: Task 2.2 and dedupe
    dict(id="notify", description="Telegram: send the alert with a plot, edit it while it lasts, post 'recovered'"),   # node: sending the messages
    dict(id="failure_alert", description="Telegram: tell the engineer that a step failed (rate limited)"),   # node: the failure alert
]   # (end of the list of nodes)


def export_workflow(path):                                          # write the workflow definition as JSON
    steps = [n["id"] for n in NODES if n["id"] != "failure_alert"]  # the normal path, in order
    spec = dict(name="server-kpi-monitor", engine="python (own scheduler loop, one run per new value)",   # what it is
                nodes=NODES,                                        # the steps
                edges=[dict(from_=a, to=b) for a, b in zip(steps, steps[1:])]   # each step feeds the next
                      + [dict(from_=s, to="failure_alert", on="error") for s in steps[1:]],   # any failing step goes to the failure alert
                settings=dict(interval_seconds="--speed (default 1.0)", recover_steps=I.RECOVER,   # settings that are written into the export
                              reopen_steps=I.REOPEN, check_every=I.CHECK_EVERY, secrets=".env (never committed)"))   # (more settings)
    Path(path).parent.mkdir(parents=True, exist_ok=True)            # make sure the folder exists
    Path(path).write_text(json.dumps(spec, indent=2), encoding="utf-8")   # write the file
    return spec                                                     # hand it back


def replay(df, start, stop, speed):                                 # the source: one value at a time
    for t in range(start, stop):                                    # every row of the replay period
        if speed > 0 and t > start:                                 # wait between values (not before the first)
            time.sleep(speed)                                       # e.g. 1 second per 5-minute value
        yield t, df["value"].iloc[t]                                # the row number and the value


def run(name, start=None, stop=None, speed=1.0, notifier=None, out=None, fail=None, quiet=False):   # the main function: replay one file as if it were live
    """Replay one file as if it were live. `fail=(step, n)` makes that step fail at the n-th value (for the demo)."""
    out = Path(out) if out else None                                # output folder (plots and logs)
    if out:                                                         # create it
        out.mkdir(parents=True, exist_ok=True)   # create the folder
    notifier = notifier or N.ConsoleNotifier(out)                   # console unless a notifier is given
    df = data.load_series(name)                                     # the cleaned series
    times, cut = df.index.to_numpy(), len(data.split(df)[0])        # the timestamps and the first test row
    start = cut if start is None else max(start, cut)               # we only replay the test period
    stop = len(df) if stop is None else min(stop, len(df))          # until the end (or earlier)
    cal = L.calibrate(name)                                         # train the models and set the limits (train part only)
    stream = L.Stream(cal, df["value"].to_numpy()[:start])          # the values that arrived before the replay starts
    mgr, wm = I.IncidentManager(cal["R"]), I.WarningManager()       # incident logic and early-warning logic
    pending, failures = [], {}                                      # messages waiting to be sent, and the failure-message times
    if not quiet:                                                   # tell what we are about to do
        print(f"replaying {name}: rows {start}..{stop - 1} ({when(times, start)} -> {when(times, stop - 1)}), {speed}s per value")   # say what we are about to do

    def forecast(ctx):                                              # step: Task 1
        if fail == ("forecast", ctx["n"]):                          # the demo failure
            raise RuntimeError("injected failure (demo)")           # simulate a broken step
        ctx["fc"] = stream.forecast()                               # the next 12 values

    def detect(ctx):                                                # step: Task 2.1
        ctx["step"] = stream.detect(ctx["fc"])                      # scores and alarms for the newest value

    def incident(ctx):                                              # step: Task 2.2 and dedupe
        step, t = ctx["step"], ctx["t"]                             # this value's results, and its row
        step["warned_idx"] = wm.last_sent if wm.last_sent is not None and t - wm.last_sent <= 6 else None   # warning in the last 30 min?
        pending.extend(mgr.update(step, stream.array()))            # incident events: open / update / close
        if wm.update(t, step["rule_alarm"], mgr.open is not None):  # early warning from the simple rule
            pending.append(("warning", None, ""))                   # (only when no incident is open)

    def notify(ctx):                                                # step: send what is waiting
        y, t, step = stream.array(), ctx["t"], ctx["step"]          # the data so far, now, this value's results
        now = (y[t], step["prev_forecast"])                         # the newest value and what the model expected for it
        while pending:                                              # work through the waiting messages in order
            kind, inc, why = pending[0]                             # the first one
            if kind == "open":                                      # a new incident: alert with a plot
                png = N.make_plot(times, y, t, step["forecast"], step["prev_forecast"], f"{name}  ({inc['severity']})")   # a plot of the last 6 hours, the forecast and what the model expected
                inc["message_id"] = notifier.send(N.alert_text(inc, name, times, "OPEN", now), png, silent=inc["severity"] == "Low")   # send the alert with the plot (Low severity = silent)
                inc["loud"] = inc["severity"] != "Low"              # did this message ping the engineer's phone?
            elif kind == "update" and inc["message_id"] is not None:   # change the alert while the incident lasts
                notifier.edit(inc["message_id"], N.alert_text(inc, name, times, "OPEN" + (f" (recurred {inc['recurrences']}x)" if inc["recurrences"] else ""), now))   # edit the alert: type changed, or the incident recurred
                if why.startswith("type") and not inc["loud"] and inc["severity"] in ("Medium", "High"):   # it became serious, but edits make no sound
                    notifier.reply(inc["message_id"], f"[UPGRADED] Incident #{inc['id']} is now {inc['severity'].upper()}: {inc['type']} confirmed ({name}).", silent=False)   # so ping them with a reply
                    inc["loud"] = True                              # now they know
            elif kind == "close" and inc["message_id"] is not None: # the incident is over
                notifier.edit(inc["message_id"], N.alert_text(inc, name, times, f"CLOSED {when(times, inc['end'])}", now))   # mark the alert as closed
                notifier.reply(inc["message_id"], N.close_text(inc, name, times, y), silent=inc["severity"] == "Low")   # and post the 'recovered' message
            elif kind == "warning":                                 # an early warning: one plain message
                png = N.make_plot(times, y, t, step["forecast"], step["prev_forecast"], f"{name}  (early warning)")   # a plot, like every alert
                notifier.send(N.warning_text(name, times, t, y[t], cal["rule_lo"], cal["rule_hi"], step["prev_forecast"]), png, silent=True)   # always silent   # send the early warning (always silent)
            pending.pop(0)                                          # sent: remove it (if sending failed we never get here)

    def report_failure(step, exc, ctx):                             # tell the engineer a step failed
        if failures.get(step, -10 ** 9) + FAIL_EVERY > ctx["n"]:    # we told them recently: stay quiet
            return   # (we told them recently)
        failures[step] = ctx["n"]                                   # remember when
        try:                                                        # sending can fail too (e.g. no connection)
            notifier.send(N.failure_text(step, name, when(times, ctx["t"]), exc), None, silent=False)   # send the failure message (loud)
        except Exception as e2:                                     # then we can only log it
            print(f"!! could not send the failure message: {e2}")   # we can only log it

    for n, (t, value) in enumerate(replay(df, start, stop, speed)): # ---- the main loop: one pass per new value
        ctx = dict(n=n, t=stream.push(value), value=value)          # the value arrives (it is always stored)
        for step_name, fn in (("forecast", forecast), ("detect", detect), ("incident", incident), ("notify", notify)):   # the four steps, in order
            try:                                                    # run the steps in order
                fn(ctx)                                             # one step
            except Exception as exc:                                # a step failed
                print(f"!! step '{step_name}' failed at {when(times, t)}: {type(exc).__name__}: {exc}")   # log it
                report_failure(step_name, exc, ctx)                 # tell the engineer
                break                                               # skip the remaining steps for this value, keep running

    rows = [dict(id=i["id"], start=when(times, i["start"]), end=when(times, i["end"]) if i.get("end") else "open",   # one line per incident for the summary table
                 type=i["type"], severity=i["severity"], announced=i["announced"], recurrences=i["recurrences"],   # (the same line, continued)
                 detectors="+".join(i["by"])) for i in mgr.all]     # one line per incident
    summary = pd.DataFrame(rows, columns=["id", "start", "end", "type", "severity", "announced", "recurrences", "detectors"])   # the incident table
    if out:                                                         # save the incident list
        summary.to_csv(out / f"incidents_{name}.csv", index=False)   # save the incident list
    return dict(incidents=summary, notifier=notifier, manager=mgr, times=times, cal=cal)   # what happened


def when(times, i):                                                 # row number -> readable time
    return N.when(times, i)                                         # (shortcut)
