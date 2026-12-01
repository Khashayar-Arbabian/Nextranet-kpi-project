import pandas as pd                                                 # pandas: tables
import pytest                                                       # test tools

from kpi import config as C                                         # our paths


@pytest.fixture(autouse=True)                                       # runs automatically before every test
def tuned_settings(tmp_path, monkeypatch):                          # give every test the tuned settings
    """The tests must not depend on files made by earlier pipeline steps, so we write the tuned settings into a temporary folder."""
    pd.DataFrame(dict(method=["per_file", "per_file"], family=["error", "zscore"],   # the detector settings chosen on train (Day 1)
                      detector=["err", "z288"], value=[0.99995, 0.9995])).to_csv(tmp_path / "detector_params.csv", index=False)   # (the settings are written to a temporary file)
    pd.DataFrame(dict(method=["rule"], value=[0.999])).to_csv(tmp_path / "warning_params.csv", index=False)   # the early-warning rule chosen on train (Day 2)
    monkeypatch.setattr(C, "TABLES", tmp_path)                      # point the code at that folder while the test runs
