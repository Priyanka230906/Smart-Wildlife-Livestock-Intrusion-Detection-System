"""Tests the phone alert (Telegram photo) WITHOUT running the whole project.

Run in the project folder:
    python test_alerts.py chatid     finds your Telegram chat id (after you pressed Start on your bot)
    python test_alerts.py telegram   sends a test photo to Telegram
    python test_alerts.py            sends the test photo

The settings are read from start_farm.bat (the lines that do NOT start with REM), so you only
fill them in once. Settings typed in the terminal are used too.
"""
import os, re, sys
import numpy as np
import cv2
import requests


def load_settings():
    """Read 'set NAME=value' lines from start_farm.bat that are not commented out."""
    if os.path.exists("start_farm.bat"):
        for line in open("start_farm.bat", encoding="utf-8", errors="ignore"):
            m = re.match(r"\s*set\s+([A-Za-z_]+)=(.*)$", line, re.I)
            if m and not line.strip().lower().startswith("rem"):
                os.environ.setdefault(m.group(1), m.group(2).strip())


def sample_photo():
    img = np.full((360, 640, 3), (40, 40, 40), np.uint8)
    cv2.rectangle(img, (150, 90), (490, 300), (0, 0, 255), 4)
    cv2.rectangle(img, (150, 50), (490, 90), (0, 0, 255), -1)
    cv2.putText(img, "INTRUSION DETECTED", (160, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(img, "TEST ALERT - tiger", (190, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    ok, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


def telegram_chatid():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("TELEGRAM_BOT_TOKEN is not set. Put it in start_farm.bat first (remove REM from that line).")
        return None
    me = requests.get(f"https://api.telegram.org/bot{token}/getMe", timeout=15).json()
    if not me.get("ok"):
        print("The bot token is not accepted:", me.get("description"), "-> copy the token from BotFather again.")
        return None
    print("Bot found:", "@" + me["result"]["username"])
    ups = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=15).json()
    chats = {}
    for u in ups.get("result", []):
        msg = u.get("message") or u.get("channel_post") or {}
        chat = msg.get("chat")
        if chat:
            chats[chat["id"]] = chat.get("first_name") or chat.get("title") or ""
    if not chats:
        print("No chat found yet. Open your bot in Telegram, press START, send the word hi, then run this again.")
        return None
    for cid, name in chats.items():
        print(f"Your chat id: {cid}   ({name})   -> put this in TELEGRAM_CHAT_ID")
    return list(chats)[0]


def test_telegram():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        print("[telegram] TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must both be filled in start_farm.bat.")
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendPhoto",
                          data={"chat_id": chat, "caption": "TEST: INTRUSION DETECTED - tiger\nSource: test_alerts.py"},
                          files={"photo": ("test.jpg", sample_photo(), "image/jpeg")}, timeout=20)
        j = r.json()
    except Exception as exc:
        print("[telegram] Could not reach Telegram:", exc, "-> check the laptop's internet connection.")
        return False
    if j.get("ok"):
        print("[telegram] OK - a test photo was sent. Check your Telegram.")
        return True
    desc = j.get("description", "")
    print("[telegram] FAILED:", desc)
    if "chat not found" in desc.lower():
        print("   -> open your bot in Telegram and press START first, and check TELEGRAM_CHAT_ID.")
    if "unauthorized" in desc.lower():
        print("   -> the bot token is wrong; copy it again from BotFather.")
    return False


if __name__ == "__main__":
    load_settings()
    what = sys.argv[1].lower() if len(sys.argv) > 1 else "all"
    if what == "chatid":
        telegram_chatid()
    elif what == "telegram":
        test_telegram()
    else:
        test_telegram()