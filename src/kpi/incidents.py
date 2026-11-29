"""Incident logic: one incident per problem, updated while it lasts, closed when the KPI is calm again."""
import numpy as np                                                  # NumPy: arrays and maths

from . import detect as D, shape as S                               # our detectors and shape tools

RECOVER = 12       # an incident closes after 12 quiet steps (1 hour without any alarm)
REOPEN = 72        # an alarm within 6 hours after an incident closed re-opens it (no second message)
COOLDOWN = 72      # at most one early warning per KPI every 6 hours
CHECK_EVERY = 3    # while an incident is young, check its type every 3 steps (15 minutes) ...
CHECK_UNTIL = 39   # ... until 39 steps (3 hours) after its start, when the full picture is known


class IncidentManager:                                              # keeps the incidents of one KPI
    def __init__(self, R):                                          # R = the file's normal range
        self.R = R                                                  # needed for the shape features
        self.open = None                                            # the incident that is open right now (or None)
        self.last_closed = None                                     # the most recently closed incident
        self.all = []                                               # every incident so far

    def _classify(self, inc, t, y):                                 # (re)decide the type and severity of an incident
        f = S.shape_features_live(y, inc["start"], t, self.R)       # shape numbers from the data so far
        typ = S.categorize_live(f["peak"], f["shift"])              # the type those numbers give
        inc["peak"], inc["shift"] = f["peak"], f["shift"]           # keep the numbers for the messages
        inc["provisional"] = f["shift"] is None                     # True while we cannot yet tell a spike from a level shift
        if S.RANK[S.ALERT_LEVEL[typ]] >= S.RANK[S.ALERT_LEVEL.get(inc["type"], "Info")]:   # never downgrade an incident
            inc["type"] = typ                                       # accept the new type
        inc["severity"] = S.ALERT_LEVEL[inc["type"]]                # severity follows the type

    def update(self, step, y):                                      # called once per new value; returns what happened
        t, events, inc = step["t"], [], self.open                   # now, the list of events, the open incident
        if inc is None:                                             # no incident is open
            if not step["alarm"]:                                   # and nothing is wrong
                return events                                       # nothing to do
            prev = self.last_closed                                 # was an incident closed recently?
            if prev is not None and t - prev["last_alarm"] <= REOPEN:   # yes: this is the same problem coming back
                prev.update(closed=False, last_alarm=t, reopens=prev["reopens"] + 1)   # re-open it
                self.open, self.last_closed = prev, None            # it is the open incident again
                if prev["announced"]:                               # people were told about it
                    prev["recurrences"] += 1                        # count the recurrence they know about
                    if prev["recurrences"] == 1:                    # say so once (later recurrences stay quiet)
                        events.append(("update", prev, "recurred")) # edit their message
                return events                                       # no new incident, no new message
            inc = dict(id=len(self.all) + 1, start=t, last_alarm=t, closed=False,   # a brand-new incident
                       announced=False, recurrences=0, reopens=0, loud=False, message_id=None, type="none",   # (not announced yet; loud = people were pinged)
                       value=step["value"], forecast=step["prev_forecast"],            # actual vs expected at the start
                       err_score=step["err_score"], z_score=step["z_score"],            # the detector scores
                       by=[n for n, a in (("forecast error", step["alarm_err"]), ("z-score", step["alarm_z"])) if a],   # who fired
                       warned_idx=step.get("warned_idx"),           # the early warning that came before, if any
                       base=float(np.median(y[max(0, t - 36): max(0, t - 2)])))   # the usual level before the incident
            self.all.append(inc)                                    # remember it
            self.open = inc                                         # and it is open
        elif step["alarm"]:                                         # an incident is open and another alarm arrives
            inc["last_alarm"] = t                                   # it goes on: extend it
        age = t - inc["start"]                                      # steps since the incident started
        if age == 0 or (age <= CHECK_UNTIL and age % CHECK_EVERY == 0):   # time to (re)check the type
            before = inc["type"]                                    # the type until now
            self._classify(inc, t, y)                               # decide again
            if not inc["announced"] and inc["severity"] != "Info":  # important enough to tell someone?
                inc["announced"] = True                             # yes
                events.append(("open", inc, ""))                    # send the first message
            elif inc["announced"] and inc["type"] != before:        # the type changed after the first message
                events.append(("update", inc, "type is now " + inc["type"]))   # update that message
        needed = RECOVER if inc["reopens"] < 2 else REOPEN          # an incident that keeps coming back needs 6 quiet hours (stops flapping)
        if t - inc["last_alarm"] >= needed:                         # enough quiet time: the incident is over
            self._classify(inc, t, y)                               # final look at the shape
            if not inc["announced"] and inc["severity"] != "Info":  # it only became important now
                inc["announced"] = True                             # announce it
                events.append(("open", inc, ""))                    # (it will be closed in the same step)
            inc.update(closed=True, end=t)                          # mark it closed
            self.open, self.last_closed = None, inc                 # nothing is open now
            if inc["announced"]:                                    # people were told about it
                events.append(("close", inc, ""))                   # tell them it is over
        return events                                               # what to send


class WarningManager:                                               # early warnings from the simple rule
    def __init__(self):                                             # nothing has happened yet
        self.last_alarm = None                                      # row of the last rule alarm
        self.last_sent = None                                       # row of the last early warning sent

    def update(self, t, rule_alarm, incident_open):                 # called once per new value
        fire = False                                                # do we send a warning now?
        if rule_alarm:                                              # the value is outside its normal range
            new_episode = self.last_alarm is None or t - self.last_alarm > D.GAP   # the first alarm after at least 1 hour without alarms
            cooled = self.last_sent is None or t - self.last_sent > COOLDOWN       # and no early warning in the last 6 hours
            if new_episode and cooled and not incident_open:        # a new episode, not too soon after the last warning, no incident
                fire = True                                         # send one early warning
            self.last_alarm = t                                     # remember this alarm
        if fire:                                                    # a warning goes out
            self.last_sent = t                                      # remember when
        return fire                                                 # True = send a warning now
