"""Alerts to the farmer's phone.

Telegram (photo + text) can go to SEVERAL people at once: the chat ids are saved on the Settings page
(the farmer, a caretaker, a neighbour, or a Telegram group). The bot token is a secret, so it is set
in start_farm.bat:  set TELEGRAM_BOT_TOKEN=...

If nothing is configured, every function here quietly does nothing.
"""
import os, re, threading, time
from datetime import datetime
import cv2



def telegram_token():
    return os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()


def parse_chat_ids(text):
    """'123, -456 789' -> ['123', '-456', '789']"""
    return [p.strip() for p in re.split(r"[,\s;]+", text or "") if p.strip()]


def resolve_chat_ids(chat_ids=None):
    """The saved chat ids, or the older single TELEGRAM_CHAT_ID setting if none are saved."""
    ids = [str(c).strip() for c in (chat_ids or []) if str(c).strip()]
    return ids or parse_chat_ids(os.environ.get("TELEGRAM_CHAT_ID", ""))


def _api(method, data, files=None):
    import requests
    return requests.post(f"https://api.telegram.org/bot{telegram_token()}/{method}", data=data, files=files, timeout=20)


def _result(cid, r):
    try:
        j = r.json()
    except Exception:
        return (cid, False, "unreadable answer from Telegram")
    return (cid, bool(j.get("ok")), "" if j.get("ok") else str(j.get("description", "error")))


def send_telegram_text(text, chat_ids=None):
    """Send a text message to every chat id. Returns [(chat_id, ok, message)]."""
    ids = resolve_chat_ids(chat_ids)
    if not telegram_token():
        return [("", False, "TELEGRAM_BOT_TOKEN is not set in start_farm.bat")]
    if not ids:
        return [("", False, "no Telegram chat id is saved on the Settings page")]
    out = []
    for cid in ids:
        try:
            out.append(_result(cid, _api("sendMessage", {"chat_id": cid, "text": text})))
        except Exception as exc:
            out.append((cid, False, str(exc)[:100]))
    for cid, ok, msg in out:
        print(f"[telegram] message to {cid}: " + ("sent" if ok else f"failed ({msg})"), flush=True)
    return out


def send_telegram_photo(photo_bytes, caption, chat_ids=None):
    ids = resolve_chat_ids(chat_ids)
    if not telegram_token() or not ids:
        return []
    out = []
    for cid in ids:
        try:
            out.append(_result(cid, _api("sendPhoto", {"chat_id": cid, "caption": caption},
                                         {"photo": ("alert.jpg", photo_bytes, "image/jpeg")})))
        except Exception as exc:
            out.append((cid, False, str(exc)[:100]))
    for cid, ok, msg in out:
        print(f"[telegram] photo to {cid}: " + ("sent" if ok else f"failed ({msg})"), flush=True)
    return out


def notify_intrusion(image, intrusions, source, chat_ids=None):
    """Photo alert on Telegram, to everyone in chat_ids. Runs in the background."""
    ids = resolve_chat_ids(chat_ids)
    if not (telegram_token() and ids):
        return
    try:
        names = ", ".join(sorted({d["animal"] for d in intrusions})) or "unknown animal"
        if isinstance(image, (str, os.PathLike)):
            with open(image, "rb") as f:
                data = f.read()
        else:
            ok, buf = cv2.imencode(".jpg", image)
            if not ok:
                return
            data = buf.tobytes()
        caption = (f"INTRUSION DETECTED: {names}\nSource: {source}\n"
                   f"Time: {datetime.now().strftime('%d %b %Y, %I:%M:%S %p')}\n"
                   "Stay indoors and do not approach the animal.")
        threading.Thread(target=send_telegram_photo, args=(data, caption, ids), daemon=True).start()
    except Exception as exc:
        print("[alert] could not prepare alert:", exc, flush=True)


def notify_text(text, chat_ids=None):
    """A plain Telegram text message (escalation warnings, status messages). Runs in the background."""
    if telegram_token() and resolve_chat_ids(chat_ids):
        threading.Thread(target=send_telegram_text, args=(text, chat_ids), daemon=True).start()