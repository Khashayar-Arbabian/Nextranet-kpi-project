"""Day 3: run the whole workflow over the test part of all 17 files (dry run) and summarise what it would have sent."""
import pandas as pd                                                 # pandas: tables

from kpi import config as C, data, detect as D, notify as N, workflow as W   # our config, loader, scoring, messages and workflow

rows, inc_rows = [], []                                             # per-file summaries, and every incident
for name in data.list_series():                                     # loop over the 17 files
    df = data.load_series(name)                                     # the series
    cut = len(data.split(df)[0])                                    # first test row
    days = (len(df) - cut) / 288                                    # length of the test part in days
    res = W.run(name, speed=0, notifier=N.ConsoleNotifier(None, show=False), quiet=True)   # replay at full speed, print nothing
    log = res["notifier"].log                                       # everything that would have been sent
    inc = res["incidents"]                                          # the incidents of this file
    announced = inc[inc["announced"].astype(bool)]                  # only incidents someone was told about
    starts = list(pd.to_datetime(announced["start"]))               # their start times
    table, false_alarms = D.score_events(starts, data.load_events(name), df.index[cut], df.index[-1] + pd.Timedelta("1min"))   # same scoring as Day 1
    sends = [m for m in log if m["kind"] == "send"]                 # new messages (not edits or replies)
    rows.append(dict(file=name, test_days=round(days, 1), incidents=len(inc), announced=len(announced),   # incidents and announced ones
                     high=int((announced.severity == "High").sum()), medium=int((announced.severity == "Medium").sum()),   # severity counts of the announced incidents
                     low=int((announced.severity == "Low").sum()),  # announced incidents by severity
                     early_warnings=sum(m["text"].startswith("[EARLY") for m in sends),   # early warnings sent
                     new_alerts=sum(m["text"].startswith("[") and not m["text"].startswith(("[EARLY", "[WORKFLOW")) for m in sends),   # incident alerts sent
                     messages_total=len(log),                       # all messages including edits and replies
                     test_windows=len(table), windows_hit=int(table["detected"].sum()),   # labeled windows in the test part, and those with an alert inside
                     false_alerts=false_alarms,                     # announced incidents outside every window
                     median_delay_min=table["delay_min"].median()))   # delay of the hits from the exact label time
    inc_rows.append(inc.assign(file=name))                          # keep the incident list
    print("done", name, len(log), "messages")                       # progress

summary = pd.DataFrame(rows)                                        # the per-file table
summary.to_csv(C.TABLES / "live_dry_run_by_file.csv", index=False)  # save it
pd.concat(inc_rows).to_csv(C.TABLES / "live_dry_run_incidents.csv", index=False)   # save every incident
pd.set_option("display.width", 250)                                 # print wide tables on one line
print(summary.drop(columns="median_delay_min").to_string(index=False))   # per-file results
tot = summary[["incidents", "announced", "high", "medium", "low", "early_warnings", "new_alerts", "messages_total",   # the columns we add up
               "test_windows", "windows_hit", "false_alerts"]].sum()   # totals over the files
print("\nTOTALS"); print(tot.to_string())                            # overall totals
fleet_days = summary["test_days"].mean()                            # one day of the whole fleet = the average test length
print(f"\nnew incident alerts per day across the 17 KPIs: {tot['new_alerts'] / fleet_days:.1f}")   # alerts per day
print(f"early warnings per day across the 17 KPIs: {tot['early_warnings'] / fleet_days:.1f}")      # warnings per day
print("median delay of the hits (minutes from the exact label):", summary["median_delay_min"].median())   # delay
