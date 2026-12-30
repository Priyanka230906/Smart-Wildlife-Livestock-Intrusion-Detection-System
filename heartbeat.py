"""Tells the farmer that the farm computer is alive.

1. A "started" message when the program starts (so the farmer sees it when power comes back),
   then a short status message every N minutes (N is set on the Settings page; 0 = off).
2. Optionally, a ping to an outside "heartbeat" service (set HEARTBEAT_URL in start_farm.bat).
   If the pings stop, that service alerts the farmer. This is the only way to learn that the farm
   computer itself has stopped, because a computer cannot report its own failure.
"""
import os, threading, time
from notifier import notify_text

LOOP_SECONDS = 20
PING_EVERY = 240          # seconds between pings of the outside service


def start(get_targets, status_text):
    def loop():
        last = {}
        last_ping = 0.0
        while True:
            now = time.time()
            try:
                for t in get_targets():
                    uid = t["uid"]
                    if uid not in last:
                        last[uid] = now
                        notify_text("Smart Farm Protection started. " + status_text(uid), t["chat_ids"])
                    elif now - last[uid] >= t["minutes"] * 60:
                        last[uid] = now
                        notify_text("Status: " + status_text(uid), t["chat_ids"])
                url = os.environ.get("HEARTBEAT_URL", "").strip()
                if url and now - last_ping >= PING_EVERY:
                    last_ping = now
                    import requests
                    requests.get(url, timeout=10)
            except Exception as exc:
                print("[heartbeat] error:", exc, flush=True)
            time.sleep(LOOP_SECONDS)
    threading.Thread(target=loop, daemon=True).start()