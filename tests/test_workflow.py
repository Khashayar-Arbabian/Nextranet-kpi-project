import json                                                         # read the export

from kpi import notify as N, workflow as W                          # the modules we are testing

NAME = "ec2_cpu_utilization_ac20cd"                                 # a real file with a clear level shift in the test part
START = 3534                                                        # a few hours before it (2014-04-14 20:59)


class BrokenNotifier:                                               # a notifier whose network is down
    def send(self, *a, **k):   # pretend to send
        raise N.NotifyError("network down")   # sending always fails
    edit = reply = send   # editing and replying fail too


def test_a_failing_step_sends_one_failure_message_and_the_replay_continues():   # check 1
    note = N.ConsoleNotifier(None, show=False)                      # records instead of printing
    res = W.run(NAME, start=START, stop=START + 60, speed=0, notifier=note, quiet=True, fail=("forecast", 5))   # fail at the 5th value
    failures = [m for m in note.log if m["text"].startswith("[WORKFLOW ERROR]")]   # failure messages
    assert len(failures) == 1 and "forecast" in failures[0]["text"] and "injected failure" in failures[0]["text"]   # exactly one failure message, naming the step and the error
    assert res["manager"] is not None                               # the replay ran to the end (no crash)


def test_the_replay_survives_a_broken_notifier():                   # check 2: Telegram down must not stop the workflow
    res = W.run(NAME, start=START, stop=START + 40, speed=0, notifier=BrokenNotifier(), quiet=True, fail=("forecast", 3))   # a broken notifier AND a failing step
    assert res["manager"] is not None                               # the replay still ran to the end without raising an error


def test_a_replay_through_a_level_shift_sends_one_alert_with_a_plot_and_a_recovery():   # check 3: the end-to-end story
    note = N.ConsoleNotifier(None, show=False)                      # records instead of printing
    W.run(NAME, start=START, stop=START + 145, speed=0, notifier=note, quiet=True)   # 12 hours around the level shift
    alerts = [m for m in note.log if m["kind"] == "send" and m["text"].startswith("[") and not m["text"].startswith("[EARLY")]   # new incident alerts
    assert len(alerts) == 1 and alerts[0]["photo"]                  # exactly one alert for the whole incident, with a plot
    assert any(m["kind"] == "edit" and m["text"].startswith("[HIGH]") for m in note.log)   # the same message was updated to High (level shift confirmed)
    assert any(m["kind"] == "reply" and m["text"].startswith("[UPGRADED]") and not m["silent"] for m in note.log)   # a loud message told them it became High
    assert any(m["kind"] == "reply" and m["text"].startswith("[RECOVERED]") for m in note.log)   # and a "recovered" message followed


def test_the_export_describes_the_failure_path_and_contains_no_secrets(tmp_path):   # check 4
    spec = W.export_workflow(tmp_path / "workflow.json")            # write the export
    text = (tmp_path / "workflow.json").read_text()                 # read it back
    assert json.loads(text)["nodes"][0]["id"] == "replay"           # it is valid JSON with the nodes
    assert any(e["to"] == "failure_alert" for e in spec["edges"])   # every step can lead to the failure alert
    assert "TOKEN" not in text.upper()                              # no token anywhere in the file
