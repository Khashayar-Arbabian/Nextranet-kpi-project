"""Messages, plots and the two ways to send them: to the console (dry run) or to Telegram."""
import io                                                           # in-memory files (for the plot image)
import os                                                           # read environment variables
import time                                                         # wait between retries

import matplotlib                                                   # plotting library
matplotlib.use("Agg")                                               # draw into memory (no window)
import matplotlib.pyplot as plt                                     # the plotting functions
import numpy as np                                                  # NumPy: arrays and maths
import pandas as pd                                                 # pandas: timestamps
import requests                                                     # web requests (Telegram)

from . import shape as S                                            # metric names


class NotifyError(Exception):                                       # raised when a message could not be sent
    pass   # nothing to add: it is just a named error


def when(times, i):                                                 # a row number as readable time text
    return str(pd.Timestamp(times[i]))[:16]                         # e.g. "2014-04-15 00:44"


# ---------------------------------------------------------------- messages (plain text, no special characters)
def alert_text(inc, name, times, status, now=None):                 # the main alert (also used when it is updated); now = (value, expected)
    typ = inc["type"] + (" (provisional)" if inc["provisional"] else "")   # "provisional" until we can see the level afterwards
    fc = inc["forecast"]                                            # what the model expected at the start
    actual = f"At start - Actual: {inc['value']:.4g} | Forecast: " + (f"{fc:.4g} | Deviation: {inc['value'] - fc:+.4g}" if fc is not None else "n/a")   # the actual-versus-forecast line of the alert
    if now is not None and now[1] is not None:                      # we also know the newest values
        actual += f"\nLatest - Actual: {now[0]:.4g} | Expected: {now[1]:.4g}"   # so the text matches the plot
    early = f"sent {when(times, inc['warned_idx'])}" if inc["warned_idx"] is not None else "none"   # was there an early warning?
    return (f"[{inc['severity'].upper()}] Incident #{inc['id']}: {typ}\n"          # severity and type
            f"KPI: {S.metric_of(name)} ({name})\n"                                  # which KPI
            f"Started: {when(times, inc['start'])}\n"                               # start time
            f"{actual}\n"                                                           # actual versus forecast
            f"Detected by: {' + '.join(inc['by'])} (error score {inc['err_score']:.1f}, z-score {min(inc['z_score'], 999):.1f})\n"   # which detector
            f"Early warning: {early}\n"                                             # early warning line
            f"Status: {status}")                                                    # open / recurred / closed


def close_text(inc, name, times, y):                                # the "recovered" message
    minutes = (inc["end"] - inc["start"]) * 5                       # how long the incident lasted
    head = f"[RECOVERED] Incident #{inc['id']} ({name})\nDuration: {minutes // 60}h {minutes % 60:02d}m ({when(times, inc['start'])} -> {when(times, inc['end'])})\nFinal type: {inc['type']}\n"
    if inc["type"] == "level shift":                                # the KPI did not return to its old level
        return head + f"KPI is stable at a new level: {inc['base']:.4g} -> {np.median(y[-12:]):.4g} (it did not return to the old level)"   # a level shift never returns to the old level
    return head + f"KPI is back to normal: now {np.median(y[-12:]):.4g} (before the incident: {inc['base']:.4g})"   # it came back


def warning_text(name, times, t, value, lo, hi, expected=None):    # the early warning (same fields as an alert, no category yet)
    fc = f" | Forecast: {expected:.4g}" if expected is not None else ""   # what the model expected for this moment
    return (f"[EARLY WARNING - low confidence] {name}\n"            # title
            f"KPI: {S.metric_of(name)} ({name})\n"                  # which KPI
            f"Time: {when(times, t)}\n"                              # when
            f"Actual: {value:.4g}{fc}\n"                             # actual versus forecast
            f"The value is outside its normal range ({lo:.4g} to {hi:.4g}). Category and severity: none yet (no anomaly confirmed).\n"   # what we see
            "An anomaly may follow within 30 minutes. In our tests only 2-4% of these warnings were followed by one, so no action is needed yet.")   # honest caveat


def failure_text(step, name, now, exc):                             # the workflow failure notice
    return f"[WORKFLOW ERROR] Step '{step}' failed for {name} at {now}: {type(exc).__name__}: {exc}\nThe replay continues with the next value."   # the text of the failure message


# ---------------------------------------------------------------- plot
def make_plot(times, y, t, forecast, expected, title):              # a small picture for the alert
    lo = max(0, t - 71)                                             # show the last 6 hours (72 values)
    fig, ax = plt.subplots(figsize=(6, 3))                          # a small figure
    ax.plot(times[lo:t + 1], y[lo:t + 1], color="#1f4e79", lw=1.2, label="actual")   # the real values
    future = times[t] + np.arange(1, len(forecast) + 1) * np.timedelta64(5, "m")     # the next 12 time points
    ax.plot(future, forecast, "--", color="tab:red", lw=1.2, label="forecast (next hour)")   # the forecast
    if expected is not None:                                        # what the model expected for the newest value
        ax.plot([times[t]], [expected], "x", color="tab:red", ms=9, label="expected now")    # a red cross
    ax.axvline(times[t], color="k", lw=0.8)                         # "now"
    ax.set_title(title, fontsize=9)                                 # title
    ax.legend(fontsize=7, loc="upper left")                         # legend
    ax.tick_params(labelsize=7)                                     # small tick labels
    fig.autofmt_xdate()                                             # slanted date labels
    buf = io.BytesIO()                                              # an in-memory file
    fig.savefig(buf, format="png", dpi=80, bbox_inches="tight")     # save the picture into it
    plt.close(fig)                                                  # free the memory
    return buf.getvalue()                                           # the PNG bytes


# ---------------------------------------------------------------- notifiers
class ConsoleNotifier:                                              # dry run: print instead of sending
    def __init__(self, out=None, show=True):                        # out = folder for the plots; show = print the messages
        self.out, self.n, self.log, self.show = out, 0, [], show    # folder, message counter, record of everything sent, print or not

    def _show(self, tag, text):                                     # print a message block
        if self.show:                                               # (quiet mode prints nothing)
            print(f"--- [console] {tag}\n{text}\n".encode("ascii", "replace").decode())   # (ascii only: safe on any console)

    def send(self, text, png=None, silent=False):                   # a new message
        self.n += 1                                                 # next message id
        if png is not None and self.out is not None:                # save the plot next to the logs
            (self.out / f"alert_{self.n}.png").write_bytes(png)     # as a PNG file
        self.log.append(dict(kind="send", id=self.n, text=text, silent=silent, photo=png is not None))   # remember it
        self._show(f"SEND #{self.n}{' (silent)' if silent else ''}{' + plot' if png else ''}", text)     # show it
        return self.n                                               # its id

    def edit(self, message_id, text):                               # change an existing message
        self.log.append(dict(kind="edit", id=message_id, text=text))   # remember it
        self._show(f"EDIT #{message_id}", text)                     # show it

    def reply(self, message_id, text, silent=False):                # a reply under an existing message
        self.n += 1                                                 # next message id
        self.log.append(dict(kind="reply", id=self.n, to=message_id, text=text, silent=silent))   # remember it
        self._show(f"REPLY #{self.n} to #{message_id}{' (silent)' if silent else ''}", text)      # show it
        return self.n                                               # its id


class TelegramNotifier:                                             # real messages through the Telegram Bot API
    def __init__(self, token, chat_id, retries=2):                  # the bot token and the chat to write to
        self.token, self.chat_id, self.retries = token, str(chat_id), retries   # keep them
        self.photos = set()                                         # ids of messages that carry a photo (edited differently)

    @classmethod   # a constructor that reads the .env file
    def from_env(cls):                                              # build it from the .env file
        from dotenv import load_dotenv                              # reads the .env file
        load_dotenv()                                               # put its values into the environment
        token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")   # the two secrets
        if not token or not chat:                                   # missing
            raise NotifyError("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing in .env")   # stop with a clear message
        return cls(token, chat)                                     # ready to use

    def _call(self, method, data, files=None):                      # one request to the Bot API
        url = f"https://api.telegram.org/bot{self.token}/{method}"  # the token is part of the address
        last = None                                                 # the last error
        for attempt in range(self.retries):                         # try a few times
            try:                                                    # network problems are normal
                r = requests.post(url, data=data, files=files, timeout=15)   # send the request
                body = r.json()                                     # Telegram answers with JSON
                if body.get("ok"):                                  # success
                    return body["result"]                           # the result (contains the message id)
                if "not modified" in str(body.get("description", "")):   # we edited a message to the same text: harmless
                    return None                                     # nothing to do
                last = f"Telegram says: {body.get('description')}"  # an error from Telegram
            except (requests.RequestException, ValueError) as e:    # no connection, timeout, bad answer
                last = f"{type(e).__name__}: {e}".replace(self.token, "<token>")   # never put the token into a message or a log
            time.sleep(1)                                           # wait a moment before the next attempt
        raise NotifyError(last)                                     # give up

    def send(self, text, png=None, silent=False):                   # a new message (with a photo if png is given)
        data = {"chat_id": self.chat_id, "disable_notification": str(silent).lower()}   # silent = no sound on the phone
        if png is not None:                                         # a photo with the text as its caption
            res = self._call("sendPhoto", {**data, "caption": text}, {"photo": ("alert.png", png, "image/png")})   # a photo, with the text as its caption
            self.photos.add(res["message_id"])                      # remember that it is a photo message
        else:                                                       # a plain text message
            res = self._call("sendMessage", {**data, "text": text})   # plain text
        return res["message_id"]                                    # its id (needed for edits and replies)

    def edit(self, message_id, text):                               # change an existing message
        if message_id in self.photos:                               # a photo message: the text is a caption
            self._call("editMessageCaption", {"chat_id": self.chat_id, "message_id": message_id, "caption": text})   # a photo: edit its caption
        else:                                                       # a text message
            self._call("editMessageText", {"chat_id": self.chat_id, "message_id": message_id, "text": text})   # a text message: edit the text

    def reply(self, message_id, text, silent=False):                # a reply under an existing message
        res = self._call("sendMessage", {"chat_id": self.chat_id, "text": text, "reply_to_message_id": message_id,   # a reply under the original message
                                         "disable_notification": str(silent).lower()})   # silent = no sound on the phone
        return res["message_id"]                                    # its id
