# Server KPI forecasting, anomaly detection and alerting

Take-home assignment for the NextraNet Data Scientist position. Data: the public Numenta Anomaly Benchmark (NAB), AWS CloudWatch part: 17 server metrics sampled every 5 minutes, 31 labeled anomalies.

The project has three parts:

| Task | What it does | Main code |
|---|---|---|
| 1. Forecasting | forecasts the next hour (12 values) of every KPI; compared with two baselines | `src/kpi/evaluate.py`, `src/kpi/model.py` |
| 2. Anomalies | two detectors, anomaly types by shape, early-warning prediction | `src/kpi/detect.py`, `shape.py`, `warn.py` |
| 3. Workflow | replays a file as if it were live and sends alerts to Telegram | `src/kpi/live.py`, `incidents.py`, `notify.py`, `workflow.py` |

The report (PDF) is the main deliverable. This README explains how to run the code and how to reproduce every number in it.

---

## 1. Setup

You need Python 3.10 or newer and git.

**Windows (PowerShell)**
```powershell
git clone <https://github.com/Khashayar-Arbabian/Nextranet-kpi-project.git>
cd Nextranet-kpi-project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

**Linux / macOS**
```bash
git clone <https://github.com/Khashayar-Arbabian/Nextranet-kpi-project.git>
cd Nextranet-kpi-project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

To install exactly the library versions used for the report, use `requirements-lock.txt` instead of `requirements.txt` (see section 4).

**Data.** The dataset is not stored in the repository. Unzip the supplied `NAB_dataset.zip` into `data/raw/` (source: https://github.com/numenta/NAB, MIT licence):

```powershell
Expand-Archive -Path NAB_dataset.zip -DestinationPath data\raw
```

You should now have `data/raw/NAB_dataset/data/realAWSCloudwatch/` (17 CSV files) and `data/raw/NAB_dataset/labels/` (two JSON files).

## 2. Reproduce every number

```powershell
pytest -q                     # 41 tests; they need only the dataset
python scripts\run_all.py     # runs every step in order (about 6 minutes on one CPU core)
```

`run_all.py` runs the tests and then every script below in order. It writes the result tables to `reports/tables/`, the figures to `reports/figures/`, the printed output of each step to `reports/logs/`, and **collects every number of the report in `reports/numbers.md`**. Use `--fast` to skip the two slowest steps (the tuning printout and the all-files dry run).

| Report content | Script | Output |
|---|---|---|
| Data findings (quirks, split, labels) | `00_profile_data.py` | `data_profile.csv`, `overview.png` |
| Baselines (last value, same time yesterday) | `01_baselines.py` | `baselines_by_file.csv`, `baselines_by_horizon.csv` |
| Model settings chosen on train only | `02a_tune.py` | printed in `reports/logs/02a_tune.log` |
| Model vs baselines, MAE and MASE per file and per horizon | `02_model.py` | `models_by_file.csv`, `models_by_horizon.csv`, `test_forecasts.csv` |
| Error analysis (residuals, where forecasts fail, metric types) | `03_error_analysis.py` | `error_by_type.csv`, `error_concentration.csv`, `residuals_over_time.png`, `worst_forecasts.png` |
| Detector scores | `04_detector_scores.py` | `detector_scores.csv` |
| Detector thresholds chosen on train only | `05_tune_detectors.py` | `detector_params.csv`, `tuning_grid_train.csv`, `tuning_train.png` |
| Detectors on the test part (precision, recall, F1, delay) | `06_score_detectors.py` | `detection_summary_test.csv`, `detection_events_test.csv`, `detections_test_events.png` |
| Anomaly types (name, count, example plot, severity) | `07_categorize.py` | `anomaly_types.csv`, `anomaly_events.csv`, `anomaly_types.png` |
| Early-warning settings chosen on train only | `08_warning_tune.py` | `warning_params.csv`, `warning_tuning_train.csv`, `warning_signal_train.png` |
| Early warning on the test part vs a threshold rule | `09_warning_test.py` | `warning_summary_test.csv` |
| Workflow definition and diagram | `11_export_workflow.py` | `workflow/workflow.json`, `workflow.png` |
| The workflow over all 17 test parts (dry run) | `12_all_files_dry_run.py` | `live_dry_run_by_file.csv`, `live_dry_run_incidents.csv` |
| Every number in one place | `13_report_numbers.py` | `reports/numbers.md` |

Scripts 10 (the live replay) and the notebooks are interactive and are not part of `run_all.py`.

## 3. Run the workflow (replay and alerts)

The replay streams the test period of one file as if it were live (one 5-minute value per `--speed` seconds) and runs the whole workflow on every new value: forecast, detection, incident logic, alerts.

**Dry run (prints the messages, sends nothing):**
```powershell
python scripts\10_run_replay.py --file ec2_cpu_utilization_ac20cd --from "2014-04-14 21:00" --to "2014-04-15 09:00" --speed 0 --out out
```

**With Telegram.** Create a bot with @BotFather, add it to a group, and put the secrets in a `.env` file in the project root (it is ignored by git; `.env.example` shows the format):
```
TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...
```
Then run the same command with `--notify telegram --speed 1` (one value per second). To see the failure handling, add `--fail-at 5`: the forecast step fails on purpose at the 5th value, a `[WORKFLOW ERROR]` message is sent, and the replay carries on.

What you will see: a silent alert with a plot when an incident starts (the same message is edited while it lasts), a loud `[UPGRADED]` reply if it turns out to be serious, and a `[RECOVERED]` reply when the KPI is calm again. Early warnings are silent and marked low confidence.

## 4. Reproducibility notes

- **The same environment gives the same numbers**, run after run.
- **A different environment can change model results slightly.** The whole project was reproduced in a fresh virtual environment (clean copy of the code, new Python packages): the data profile, the baselines, the detector results on the test part, the simple threshold rule and the workflow dry run were **identical**. Numbers that depend on the trained gradient-boosting models differed slightly (the model's MASE by up to 0.7%; one anomaly-type count by one event; one early-warning model setting moved to the next grid value). The conclusions did not change. For the report, use the numbers in `reports/numbers.md` from one run.
- To recreate the exact environment of the report: `pip install -r requirements-lock.txt`. The versions used for the report are recorded there.
- The tests are self-contained (they do not need any pipeline output).

## 5. Repository layout

```
src/kpi/            the code (config, data, evaluate, model, detect, shape, warn, live, incidents, notify, workflow)
scripts/            one script per step (00 to 13) and run_all.py
tests/              41 tests (loader and split, evaluation, model, detectors, shapes, warnings, live code, incidents, Telegram client, workflow)
notebooks/          step-by-step notebooks for the loader and the evaluation functions
notes/              working notes
reports/tables/     result tables (CSV)      reports/figures/   figures (PNG)      reports/numbers.md   all numbers of the report
workflow/           workflow.json (the exported workflow)
data/raw/           the dataset (not in the repository)
```

## 6. Method in short, and the decisions to know about

**Data.** 12 rows in two files carry one duplicated timestamp (03:00:00 on the clock-change day); they are the real 02:xx hour and are re-stamped (assumption: they are in chronological order). Every file is put on a regular 5-minute grid; 18 missing points in 5 files are filled by interpolation and flagged (they are excluded from error metrics). Each file is split by time: first 70 % train, last 30 % test. All settings are chosen on train only. One window whose label lies in train but which reaches into the test part is excluded from test scoring.

**Task 1.** Forecast origins every hour, 12 steps (5 to 60 minutes) each. Baselines: last value, same time yesterday (and, as an extra reference, the average of the last hour). Model: gradient boosting (one model per file and horizon, trained to predict the *change* from the last value, absolute-error loss; 28 features from the last 2 hours plus yesterday's value and the time of day). Metrics: MAE and MASE per file and per horizon; MASE scale = mean one-step change in train. Known caveat: for `ec2_network_in_257a54` the train part is about 50 times noisier than the test part, so its MASE is an artifact (the ratio to the baseline is reported next to it).

**Task 2.1.** Detectors: a rolling z-score, and one based on the model's 5-minute-ahead forecast error (cross-fitted on train so that its errors are honest). Alarms less than one hour apart form one detection. Event-level scoring against the labeled windows: a hit is a detection inside a window, a false alarm is a detection outside all windows, delay is measured from the exact label time. Thresholds were first one global number for all files (it failed on test, because score scales differ by file); per-file thresholds (a quantile of each file's own train scores) were added afterwards. Both are reported, in that order; the per-file method was added after seeing the global one fail on test, so its test numbers are slightly optimistic as a test of that design choice.

**Task 2.2.** Detected events are grouped by two shape numbers (the peak and the level change afterwards, in units of the file's normal range) into level shift, spike, moderate excursion and minor deviation, with a suggested severity. The thresholds are a judgment and were not tuned on any metric.

**Task 2.3.** From the last 2 hours, predict whether a labeled anomaly time falls in the next 30 minutes. A pooled model (inputs converted to per-file percentiles) is compared with a simple threshold rule. Variant A learns from the exact labels only (22 anomalies in train); variant B also learns from anomalies found by the forecast-error detector in the train part. Both are scored on the exact test labels. A warning is the start of an alarm episode. Result: no useful early warning (see the report).

**Task 3.** Plain Python workflow with its own scheduler loop (one run per new value). Live code never sees the future (tests show that it gives exactly the same alarms as the offline code). One incident per problem: opened at the first alarm, re-checked while young, closed after an hour without alarms, re-opened (not duplicated) if the problem returns within 6 hours. Failures of any step produce one notification and the replay continues.

## 7. Limitations

Only 9 labeled anomalies lie in the test parts (3 of them have no visible signature), so all detection and warning numbers are very uncertain. Early warning is at chance level on this data. After a level shift the noise level changes and the models, trained on the old regime, keep firing; a real system would re-calibrate. The replay uses the cleaned series, and the loader fills 18 missing points using both neighbours.

## 8. AI assistants used

I used Claude (Anthropic) as a learning and pair-programming assistant, especially when I worked outside my strongest areas. It helped me break down the assignment, clarify daily next steps, explore architecture and implementation options, explain algorithms, draft and debug Python code, and design or improve tests. Claude also helped draft and structure an earlier version of this report, which I reviewed and adapted. I used ChatGPT (OpenAI) to review the completed project against the assignment, check its implementation and workflow, inspect execution outputs and saved metrics, cross-check calculations, and draft and refine this report. It also helped assemble the Word document and integrate project-generated tables and figures. I made the final technical and methodological decisions. I reviewed AI-assisted code, ran scripts and tests, investigated failures, checked outputs, and modified code when needed. I remain responsible for the implementation and conclusions and can explain my methods and decisions. AI did not generate data or experimental results. I exported the Word report to PDF using LibreOffice.

## 9. Licence and data

Code: written for this assignment. Data: Numenta Anomaly Benchmark, MIT licence (https://github.com/numenta/NAB).
