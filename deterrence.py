from pathlib import Path
import os, sys, threading, struct, math, wave
BASE_DIR = Path(__file__).resolve().parent
ALARM_PATH = BASE_DIR / "alarm.wav"          # optional: your own sound file, used if present
SIREN_PATH = BASE_DIR / "siren_alert.wav"    # generated automatically
MAX_SECONDS = 60                              # safety: the alarm stops by itself after this long
# Optional: switch a REAL siren / strobe on the farm through a Wi-Fi relay or smart plug.
# Set these in the terminal (see chat instructions); if not set, only the laptop speaker is used.
#   $env:SIREN_ON_URL="http://192.168.1.50/relay/0?turn=on"
#   $env:SIREN_OFF_URL="http://192.168.1.50/relay/0?turn=off"

def _make_siren(path, beeps=14, beep_ms=70, gap_ms=30, tail_ms=350, rate=22050):
    """Fast, loud beep pattern: full-volume square wave alternating two pitches."""
    frames = bytearray()
    for i in range(beeps):
        freq = 2200 if i % 2 == 0 else 1500
        for n in range(int(rate * beep_ms / 1000)):
            frames += struct.pack("<h", 32000 if math.sin(2 * math.pi * freq * n / rate) >= 0 else -32000)
        frames += b"\x00\x00" * int(rate * gap_ms / 1000)
    frames += b"\x00\x00" * int(rate * tail_ms / 1000)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(bytes(frames))

try:
    _make_siren(SIREN_PATH)
except Exception:
    pass

_timer = None

SIREN_URLS = {"on": "", "off": ""}            # set from the Settings page; the older SIREN_ON_URL / SIREN_OFF_URL settings still work

def set_siren_urls(on="", off=""):
    SIREN_URLS["on"], SIREN_URLS["off"] = (on or "").strip(), (off or "").strip()

def _url_for(var):
    return SIREN_URLS["on" if var == "SIREN_ON_URL" else "off"] or os.environ.get(var, "").strip()

def call_siren(var):
    """Switch the real siren (relay) on or off and WAIT for the answer. Returns (ok, message). Used by the test buttons."""
    url = _url_for(var)
    if not url:
        return False, "no address is saved for this"
    try:
        import requests
        r = requests.get(url, timeout=5)
        return r.ok, f"the relay answered {r.status_code}"
    except Exception as exc:
        return False, f"could not reach the relay: {str(exc)[:80]}"

def _call_url(var):
    url = _url_for(var)
    if not url:
        return
    def go():
        try:
            import requests
            requests.get(url, timeout=5)
        except Exception as exc:
            print(f"[siren] could not reach the relay ({var}):", exc, flush=True)
    threading.Thread(target=go, daemon=True).start()

def trigger_alarm():
    """Start the beep. It repeats until stop_alarm() is called (or MAX_SECONDS pass)."""
    global _timer
    _call_url("SIREN_ON_URL")                      # real siren / strobe on the farm (optional)
    try:
        if sys.platform.startswith("win"):
            import winsound
            path = ALARM_PATH if ALARM_PATH.exists() else SIREN_PATH
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
            if _timer:
                _timer.cancel()
            _timer = threading.Timer(MAX_SECONDS, stop_alarm)
            _timer.daemon = True
            _timer.start()
        else:
            print("\a", end="", flush=True)
        return True
    except Exception:
        return False

def stop_alarm():
    global _timer
    _call_url("SIREN_OFF_URL")
    try:
        if sys.platform.startswith("win"):
            import winsound
            winsound.PlaySound(None, winsound.SND_PURGE)
        if _timer:
            _timer.cancel()
            _timer = None
    except Exception:
        pass