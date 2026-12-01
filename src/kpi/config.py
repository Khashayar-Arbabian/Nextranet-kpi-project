from pathlib import Path                                          # Path: a tool for working with file and folder paths

ROOT = Path(__file__).resolve().parents[2]                        # the project folder: this file's location, then 3 levels up (kpi -> src -> project)
RAW = ROOT / "data" / "raw" / "NAB_dataset"                       # the unzipped dataset folder
SERIES_DIR = RAW / "data" / "realAWSCloudwatch"                   # the folder with the 17 CSV files
LABELS = RAW / "labels" / "combined_labels.json"                  # the file with the exact anomaly times
WINDOWS = RAW / "labels" / "combined_windows.json"                # the file with the anomaly windows
TABLES = ROOT / "reports" / "tables"                              # where result tables (CSV) are saved
FIGURES = ROOT / "reports" / "figures"                            # where figures (PNG) are saved
TABLES.mkdir(parents=True, exist_ok=True)                         # make sure both folders exist (also on a fresh clone)
FIGURES.mkdir(parents=True, exist_ok=True)                        # (no error if they already exist)

STEP = "5min"                                                     # the time between two readings
TRAIN_FRAC = 0.7                                                  # the first 70% of each file is train, the rest is test
HORIZON = 12                                                      # we forecast 12 values ahead (12 x 5 min = 1 hour)
