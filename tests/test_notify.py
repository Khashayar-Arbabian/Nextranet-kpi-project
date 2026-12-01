import numpy as np                                                  # NumPy: arrays and maths
import pandas as pd                                                 # pandas: timestamps
import pytest                                                       # test tools
import requests                                                     # (to fake a network error)

from kpi import notify as N                                         # the module we are testing


class FakeResponse:                                                 # a pretend answer from Telegram
    def __init__(self, body):   # remember what Telegram should answer
        self.body = body                                            # what it will say

    def json(self):   # the JSON answer
        return self.body                                            # the JSON answer


def fake_post(calls, body=None):                                    # build a pretend requests.post that records its calls
    def post(url, data=None, files=None, timeout=None):             # same signature as the real one
        calls.append(dict(url=url, data=data, files=files))         # remember the call
        return FakeResponse(body or {"ok": True, "result": {"message_id": 7}})   # answer "ok, message 7"
    return post   # hand the pretend post back


def test_telegram_send_photo_edit_and_reply(monkeypatch):           # check 1: the right Bot API calls
    calls = []                                                      # recorded calls
    monkeypatch.setattr(requests, "post", fake_post(calls))         # use the pretend post instead of the network
    tg = N.TelegramNotifier("TOKEN123", 42)                         # a notifier with a fake token and chat
    mid = tg.send("hello", png=b"PNG", silent=True)                 # a photo message, silent
    assert mid == 7 and calls[0]["url"].endswith("/botTOKEN123/sendPhoto")   # the photo endpoint, message id returned
    assert calls[0]["data"]["caption"] == "hello" and calls[0]["data"]["chat_id"] == "42"   # text is the caption
    assert calls[0]["data"]["disable_notification"] == "true" and "photo" in calls[0]["files"]   # silent, with the photo
    tg.edit(7, "changed")                                           # edit that message
    assert calls[1]["url"].endswith("/editMessageCaption") and calls[1]["data"]["caption"] == "changed"   # a photo is edited via its caption
    tg.reply(7, "done")                                             # reply under it
    assert calls[2]["url"].endswith("/sendMessage") and calls[2]["data"]["reply_to_message_id"] == 7   # a reply to message 7


def test_network_errors_never_leak_the_token(monkeypatch):          # check 2: secrets stay secret
    def broken(url, **kw):                                          # a pretend network failure whose text contains the URL
        raise requests.ConnectionError(f"cannot connect to {url}")   # the error text contains the URL (and so the token)
    monkeypatch.setattr(requests, "post", broken)                   # use it
    monkeypatch.setattr(N.time, "sleep", lambda s: None)            # do not really wait between retries
    with pytest.raises(N.NotifyError) as e:                         # sending must fail with our own error
        N.TelegramNotifier("SECRET-TOKEN", 1).send("x")             # try to send
    assert "SECRET-TOKEN" not in str(e.value)                       # the token must not appear in the error text


def test_alert_text_has_everything_the_brief_asks_for():            # check 3: file and metric, category, severity, start, actual vs forecast
    times = pd.date_range("2014-04-15 00:00", periods=10, freq="5min").to_numpy()   # some timestamps
    inc = dict(id=3, type="level shift", provisional=False, severity="High", start=4, value=99.0, forecast=33.0,   # a fake incident
               by=["forecast error"], err_score=41.2, z_score=9.0, warned_idx=None)   # a fake incident
    text = N.alert_text(inc, "ec2_cpu_utilization_ac20cd", times, "OPEN")   # the message
    for part in ["EC2 CPU utilization", "ec2_cpu_utilization_ac20cd", "level shift", "[HIGH]", "Started: 2014-04-15 00:20",   # every required piece of information
                 "Actual: 99", "Forecast: 33", "Deviation: +66", "Status: OPEN"]:   # every required piece
        assert part in text                                         # must be in the message


def test_early_warning_text_names_the_kpi_and_shows_actual_versus_forecast():   # check 4: the early warning carries the same basic facts
    times = pd.date_range("2014-04-15 00:00", periods=10, freq="5min").to_numpy()   # some timestamps
    text = N.warning_text("ec2_cpu_utilization_ac20cd", times, 4, 55.0, 20.0, 48.0, expected=33.0)   # the message
    for part in ["[EARLY WARNING", "EC2 CPU utilization", "ec2_cpu_utilization_ac20cd", "Time: 2014-04-15 00:20", "Actual: 55 | Forecast: 33"]:   # the facts
        assert part in text                                         # must be in the message
