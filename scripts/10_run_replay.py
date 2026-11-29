"""Day 3: replay the test period of one file as if it were live; alerts go to Telegram (or the console)."""
import argparse                                                     # read command-line options
from pathlib import Path                                            # file paths

import pandas as pd                                                 # pandas: timestamps and tables

from kpi import config as C, data, notify as N, workflow as W       # our config, loader, messages and workflow

ap = argparse.ArgumentParser()                                      # the list of options
ap.add_argument("--file", default="ec2_cpu_utilization_ac20cd")     # which KPI file to replay
ap.add_argument("--from", dest="start", default=None)               # start time, e.g. "2014-04-14 21:00" (default: start of the test period)
ap.add_argument("--to", dest="stop", default=None)                  # stop time (default: end of the file)
ap.add_argument("--speed", type=float, default=1.0)                 # seconds per 5-minute value (1.0 = as asked in the brief; 0 = as fast as possible)
ap.add_argument("--notify", choices=["console", "telegram"], default="console")   # where the messages go
ap.add_argument("--fail-at", type=int, default=None)                # make the forecast step fail at this value (to demo the failure message)
ap.add_argument("--out", default=str(C.ROOT / "out"))               # folder for plots and the incident list
args = ap.parse_args()                                              # read what the user typed

df = data.load_series(args.file)                                    # the series (to turn times into row numbers)
row = lambda s: None if s is None else int(df.index.get_indexer([pd.Timestamp(s)], method="nearest")[0])   # time text -> row number
notifier = N.TelegramNotifier.from_env() if args.notify == "telegram" else None   # Telegram needs the .env file; console needs nothing
result = W.run(args.file, start=row(args.start), stop=None if args.stop is None else row(args.stop) + 1,   # run the replay
               speed=args.speed, notifier=notifier, out=Path(args.out),   # the speed, the notifier and the output folder
               fail=("forecast", args.fail_at) if args.fail_at is not None else None)   # optional demo failure at the n-th value
print("\nINCIDENTS")                                                # summary at the end
print(result["incidents"].to_string(index=False))                   # one line per incident
