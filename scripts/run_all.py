"""Run every step of the project in order, so that every number in the report can be reproduced with one command."""
import argparse                                                     # read command-line options
import subprocess                                                   # run the other scripts
import sys                                                          # the Python that is running this script
import time                                                         # measure how long each step takes
from pathlib import Path                                            # file paths

ROOT = Path(__file__).resolve().parents[1]                          # the project folder
STEPS = [                                                           # (what it does, how to run it), in the order they must run
    ("tests", ["-m", "pytest", "-q"]),   # step: tests
    ("data profile and overview figure", ["scripts/00_profile_data.py"]),   # step: data profile and overview figure
    ("baselines (last value, yesterday)", ["scripts/01_baselines.py"]),   # step: baselines (last value, yesterday)
    ("model settings chosen on train only", ["scripts/02a_tune.py"]),   # step: model settings chosen on train only
    ("model vs baselines on the test part", ["scripts/02_model.py"]),   # step: model vs baselines on the test part
    ("error analysis", ["scripts/03_error_analysis.py"]),   # step: error analysis
    ("detector scores", ["scripts/04_detector_scores.py"]),   # step: detector scores
    ("detector thresholds chosen on train only", ["scripts/05_tune_detectors.py"]),   # step: detector thresholds chosen on train only
    ("detectors scored on the test part", ["scripts/06_score_detectors.py"]),   # step: detectors scored on the test part
    ("anomaly types", ["scripts/07_categorize.py"]),   # step: anomaly types
    ("early-warning settings chosen on train only", ["scripts/08_warning_tune.py"]),   # step: early-warning settings chosen on train only
    ("early warning scored on the test part", ["scripts/09_warning_test.py"]),   # step: early warning scored on the test part
    ("workflow export and diagram", ["scripts/11_export_workflow.py"]),   # step: workflow export and diagram
    ("all 17 files through the workflow (dry run)", ["scripts/12_all_files_dry_run.py"]),   # step: all 17 files through the workflow (dry run)
    ("collect every number for the report", ["scripts/13_report_numbers.py"]),   # step: collect every number for the report
]   # (end of the list)
SLOW = {"scripts/02a_tune.py", "scripts/12_all_files_dry_run.py"}   # the two slowest steps (skipped with --fast)

ap = argparse.ArgumentParser()                                      # the list of options
ap.add_argument("--fast", action="store_true")                      # skip the two slowest steps (tuning printout and the dry run)
args = ap.parse_args()                                              # read what the user typed

logs = ROOT / "reports" / "logs"                                    # every step writes its printed output here
logs.mkdir(parents=True, exist_ok=True)                             # create the folder
start = time.time()                                                 # start of the whole run
for what, cmd in STEPS:                                             # go through the steps in order
    if args.fast and cmd[0] in SLOW:                                # a slow step in fast mode
        print(f"skip   {what}")                                     # say so
        continue                                                    # and move on
    t0 = time.time()                                                # start of this step
    done = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True)   # run it and capture what it prints
    name = cmd[0].replace("scripts/", "").replace(".py", "").replace("-m", "pytest")   # a name for the log file
    (logs / f"{name}.log").write_text(done.stdout + done.stderr, encoding="utf-8")   # save its output
    print(f"{'ok    ' if done.returncode == 0 else 'FAILED'} {what} ({time.time() - t0:.0f} s)")   # report the result
    if done.returncode != 0:                                        # a step failed
        print(done.stdout[-1500:], done.stderr[-1500:])             # show the end of its output
        sys.exit(1)                                                 # stop: later steps depend on this one
print(f"\nall steps finished in {(time.time() - start) / 60:.1f} minutes; logs are in reports/logs/, numbers in reports/numbers.md")   # (end of the list)
