import os, re, json, uuid, time, threading, secrets
from datetime import datetime, timedelta
import csv, io
from functools import wraps
from pathlib import Path

import cv2
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, send_from_directory, Response
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

from animal_detection import AnimalDetector
from db import get_connection, init_db
from intrusion_logic import classify_intrusions, LIVESTOCK as LIVESTOCK_SET
from deterrence import trigger_alarm, stop_alarm
from notifier import notify_intrusion, notify_text, send_telegram_text, parse_chat_ids
import heartbeat
import deterrence
import safety_guide
from safety_guide import advice_for, short_tip
from monitor_service import CameraWorker
from collections import deque

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp", "mp4", "avi", "mov", "mkv", "m4v"}
MAX_CONTENT_LENGTH = 300 * 1024 * 1024

app = Flask(__name__)
app.secret_key = os.environ.get("SMART_FARM_SECRET_KEY", "change-this-secret-before-real-deployment")
app.config["PERMANENT_SESSION_LIFETIME"] = 60 * 60 * 24 * 30
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

detector = None
detector_lock = threading.Lock()
_live_state = {"state": "none"}   # intrusion / livestock / none, read by the live page border

app.jinja_env.globals["advice_for"] = advice_for

DEFAULT_SETTINGS = {"forest_helpline": "1926", "escalation_seconds": 120, "telegram_chat_ids": "", "heartbeat_minutes": 0, "auto_start_cameras": 0,
                    "siren_on_url": "", "siren_off_url": ""}

def get_settings(uid):
    """The farmer's own settings, or the defaults if nothing is saved or MySQL is off."""
    out = dict(DEFAULT_SETTINGS)
    conn = get_connection()
    if conn is None:
        return out
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT * FROM user_settings WHERE user_id=%s", (uid,))
        row = cur.fetchone()
        cur.close()
        if row:
            for key, default in DEFAULT_SETTINGS.items():
                value = row.get(key)
                if value is not None and value != "":
                    out[key] = int(value) if isinstance(default, int) else value
        if not str(out["telegram_chat_ids"]).strip():
            # An account with no Telegram chat of its own uses the chat that was saved
            # most recently by any account, so the alert still reaches the owner's phone.
            cur = conn.cursor(dictionary=True)
            cur.execute("SELECT telegram_chat_ids FROM user_settings WHERE telegram_chat_ids <> '' "
                        "ORDER BY updated_at DESC LIMIT 1")
            fallback = cur.fetchone()
            cur.close()
            if fallback and fallback.get("telegram_chat_ids"):
                out["telegram_chat_ids"] = fallback["telegram_chat_ids"]
    except Exception:
        app.logger.exception("Could not read settings")
    finally:
        conn.close()
    return out

def alert_kwargs(uid):
    """Who must be warned: the Telegram chats of this farmer."""
    st = get_settings(uid)
    return {"chat_ids": parse_chat_ids(st["telegram_chat_ids"])}

def load_siren_settings():
    """At start-up: use the siren relay addresses saved on the Settings page."""
    conn = get_connection()
    if conn is None:
        return
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT siren_on_url, siren_off_url FROM user_settings WHERE siren_on_url <> '' ORDER BY updated_at DESC LIMIT 1")
        row = cur.fetchone()
        cur.close()
        if row:
            deterrence.set_siren_urls(row["siren_on_url"], row["siren_off_url"])
            print("[siren] the farm siren relay is set up (Settings page).", flush=True)
    except Exception:
        pass
    finally:
        conn.close()

def chat_ids_of(uid):
    return parse_chat_ids(get_settings(uid)["telegram_chat_ids"])

def tel_number(text):
    return re.sub(r"[^0-9+]", "", text or "")

# ---------------------------------------------------------------------------
# ACCOUNTS: password rules and password recovery (security question)
# ---------------------------------------------------------------------------
SECURITY_QUESTIONS = [
    "What was the name of your first pet?",
    "What is your mother's maiden name?",
    "What was the name of your primary school?",
    "In which town or village were you born?",
    "What is your favourite childhood friend's name?",
    "What was your first mobile phone brand?",
]
RESET_MAX_TRIES, RESET_WINDOW = 5, 15 * 60        # at most 5 wrong answers per 15 minutes for one email
_reset_tries = {}
_columns_ready = {"done": False}

def password_problem(pw):
    """None if the password is strong enough, otherwise a message that says what is missing."""
    if len(pw) < 8:
        return "Use a password with at least 8 characters."
    if not re.search(r"[A-Za-z]", pw):
        return "The password must contain at least one letter."
    if not re.search(r"[0-9]", pw):
        return "The password must contain at least one number."
    if not re.search(r"[^A-Za-z0-9]", pw):
        return "The password must contain at least one special symbol, for example ! @ # $ % & *"
    return None

def norm_answer(text):
    """Security answers are compared without caring about capital letters or extra spaces."""
    return re.sub(r"\s+", " ", (text or "").strip().lower())

def ensure_account_columns():
    """Adds the two security-question columns to the users table the first time (safe to run again and again)."""
    if _columns_ready["done"]:
        return True
    conn = get_connection()
    if conn is None:
        return False
    try:
        cur = conn.cursor()
        for col, ddl in (("security_question", "VARCHAR(160) NULL"), ("security_answer_hash", "VARCHAR(255) NULL")):
            cur.execute("SHOW COLUMNS FROM users LIKE %s", (col,))
            if not cur.fetchall():
                cur.execute(f"ALTER TABLE users ADD COLUMN {col} {ddl}")
        conn.commit()
        cur.close()
        _columns_ready["done"] = True
        return True
    except Exception:
        app.logger.exception("Could not prepare the account security columns")
        return False
    finally:
        conn.close()

def _too_many_tries(email):
    now = time.time()
    tries = [t for t in _reset_tries.get(email, []) if now - t < RESET_WINDOW]
    _reset_tries[email] = tries
    return len(tries) >= RESET_MAX_TRIES

@app.context_processor
def inject_livestock():
    data = {"LIVESTOCK_NAMES": sorted(LIVESTOCK_SET),
            "forest_helpline": DEFAULT_SETTINGS["forest_helpline"], "forest_tel": DEFAULT_SETTINGS["forest_helpline"]}
    uid = session.get("user_id")
    if uid:
        st = get_settings(uid)
        data["forest_helpline"], data["forest_tel"] = st["forest_helpline"], tel_number(st["forest_helpline"])
    return data

def shrink(img, max_w=960):
    """Downscale big photos/frames so detection stays fast."""
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    return cv2.resize(img, (max_w, int(h * max_w / w)))

def get_detector():
    global detector
    with detector_lock:
        if detector is None:
            detector = AnimalDetector()
    return detector

def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("user_id"):
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapper

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def current_user():
    if not session.get("user_id"):
        return None
    conn = get_connection()
    if conn is None:
        return {"id": session["user_id"], "full_name": session.get("full_name", "Farmer"), "email": session.get("email", "")}
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT id, full_name, email FROM users WHERE id=%s", (session["user_id"],))
        user = cur.fetchone()
        cur.close()
        return user
    finally:
        conn.close()

def log_incidents(user_id, detections, source_name, source_type, image_name=None):
    intrusions = classify_intrusions(detections)
    conn = get_connection()
    if conn is not None:
        try:
            cur = conn.cursor()
            for item in intrusions:
                cur.execute("""INSERT INTO incidents
                    (user_id, animal, confidence, source_name, source_type, camera_zone, incident_status, deterrence_status, image_name, created_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    (user_id, item["animal"], item["confidence"], source_name, source_type,
                     "Uploaded demo" if source_type == "demo" else "Registered camera",
                     "Active", "Triggered", image_name, datetime.now()))
            conn.commit()
            cur.close()
        finally:
            conn.close()
    return intrusions

@app.errorhandler(413)
def too_large(_):
    flash("That file is too large. Please choose a file under 300 MB.", "danger")
    return redirect(request.referrer or url_for("monitor"))

@app.route("/")
def index():
    if session.get("user_id"):
        return render_template("welcome.html", user=current_user(), returning=True)
    return render_template("welcome.html", user=None, returning=False)

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        phone = request.form.get("phone", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")
        question = request.form.get("security_question", "").strip()
        answer = norm_answer(request.form.get("security_answer", ""))
        if not full_name or not email or not password:
            flash("Please fill in your name, email and password.", "danger")
        elif password_problem(password):
            flash(password_problem(password), "danger")
        elif password != confirm:
            flash("The passwords do not match.", "danger")
        elif question not in SECURITY_QUESTIONS or len(answer) < 3:
            flash("Choose a security question and type an answer (at least 3 characters). You will need it if you forget your password.", "danger")
        else:
            conn = get_connection()
            if conn is None:
                flash("MySQL is not connected. Start MySQL in XAMPP and run database.sql in phpMyAdmin.", "danger")
            else:
                try:
                    ensure_account_columns()
                    cur = conn.cursor()
                    cur.execute("""INSERT INTO users (full_name,email,phone,password_hash,created_at,security_question,security_answer_hash)
                                   VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                                (full_name, email, phone, generate_password_hash(password), datetime.now(),
                                 question, generate_password_hash(answer)))
                    conn.commit()
                    flash("Registration successful. Please log in.", "success")
                    return redirect(url_for("login"))
                except Exception as exc:
                    if "Duplicate" in str(exc) or "1062" in str(exc) or "UNIQUE" in str(exc):
                        flash("An account with that email already exists. Please log in.", "warning")
                    else:
                        app.logger.exception("Registration failed")
                        flash("Registration could not be completed. Check the MySQL connection and table setup.", "danger")
                finally:
                    conn.close()
    return render_template("auth.html", mode="register", questions=SECURITY_QUESTIONS, form=request.form)

@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        remember = request.form.get("remember") == "on"
        conn = get_connection()
        if conn is None:
            flash("MySQL is not connected. Start MySQL in XAMPP and run database.sql in phpMyAdmin.", "danger")
        else:
            try:
                cur = conn.cursor(dictionary=True)
                cur.execute("SELECT * FROM users WHERE email=%s", (email,))
                user = cur.fetchone()
                cur.close()
                if user and check_password_hash(user["password_hash"], password):
                    session.clear()
                    session["user_id"] = user["id"]
                    session["full_name"] = user["full_name"]
                    session["email"] = user["email"]
                    session.permanent = remember
                    return redirect(url_for("dashboard"))
                flash("Email or password is incorrect.", "danger")
            finally:
                conn.close()
    return render_template("auth.html", mode="login")

@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    """Two steps: 1) the email address shows the security question, 2) the right answer lets the farmer choose a new password."""
    if session.get("user_id"):
        return redirect(url_for("dashboard"))
    step, question, email = "email", "", request.form.get("email", "").strip().lower()
    if request.method == "POST":
        stage = request.form.get("stage", "email")
        conn = get_connection()
        if conn is None:
            flash("MySQL is not connected. Start MySQL in XAMPP first.", "danger")
        else:
            try:
                ensure_account_columns()
                cur = conn.cursor(dictionary=True)
                cur.execute("SELECT * FROM users WHERE email=%s", (email,))
                user = cur.fetchone()
                cur.close()
                has_q = bool(user and user.get("security_question") and user.get("security_answer_hash"))
                if not has_q:
                    flash("We could not find a recovery question for that email address. "
                          "If you registered before this feature existed, please contact the farm administrator.", "danger")
                elif stage == "email":
                    step, question = "reset", user["security_question"]
                else:
                    step, question = "reset", user["security_question"]
                    answer = norm_answer(request.form.get("security_answer", ""))
                    new_pw = request.form.get("password", "")
                    confirm = request.form.get("confirm_password", "")
                    if _too_many_tries(email):
                        flash("Too many wrong answers. Please wait 15 minutes and try again.", "danger")
                    elif not check_password_hash(user["security_answer_hash"], answer):
                        _reset_tries.setdefault(email, []).append(time.time())
                        flash("That answer is not correct. Please try again.", "danger")
                    elif password_problem(new_pw):
                        flash(password_problem(new_pw), "danger")
                    elif new_pw != confirm:
                        flash("The passwords do not match.", "danger")
                    else:
                        cur = conn.cursor()
                        cur.execute("UPDATE users SET password_hash=%s WHERE id=%s", (generate_password_hash(new_pw), user["id"]))
                        conn.commit()
                        cur.close()
                        _reset_tries.pop(email, None)
                        flash("Your password has been changed. Please log in with the new password.", "success")
                        return redirect(url_for("login"))
            except Exception:
                app.logger.exception("Password recovery failed")
                flash("Password recovery could not be completed. Check the MySQL connection.", "danger")
            finally:
                conn.close()
    return render_template("auth.html", mode="forgot", step=step, question=question, email=email)

@app.route("/logout", methods=["POST", "GET"])
def logout():
    name = session.get("full_name", "")
    session.clear()
    session["goodbye_name"] = name.split(" ")[0] if name else ""
    return redirect(url_for("goodbye"))

@app.route("/goodbye")
def goodbye():
    return render_template("goodbye.html", name=session.pop("goodbye_name", ""))

def _bars(rows, label="label"):
    """[{'label', 'n'}] -> adds pct (0-100) for drawing bars."""
    top = max([int(r["n"]) for r in rows] or [0])
    return [{"label": str(r[label]), "n": int(r["n"]), "pct": (max(3, round(100 * int(r["n"]) / top)) if int(r["n"]) else 0)} for r in rows]

def dashboard_charts(uid):
    out = {"animals": [], "sources": [], "days": [], "hours": []}
    conn = get_connection()
    if conn is None:
        return out
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT animal AS label, COUNT(*) AS n FROM incidents WHERE user_id=%s GROUP BY animal ORDER BY n DESC LIMIT 8", (uid,))
        out["animals"] = _bars(cur.fetchall())
        cur.execute("""SELECT COALESCE(source_name, source_type) AS label, COUNT(*) AS n FROM incidents WHERE user_id=%s
                       GROUP BY COALESCE(source_name, source_type) ORDER BY n DESC LIMIT 6""", (uid,))
        out["sources"] = _bars(cur.fetchall())
        since = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=13)
        cur.execute("SELECT DATE(created_at) AS d, COUNT(*) AS n FROM incidents WHERE user_id=%s AND created_at >= %s GROUP BY DATE(created_at)", (uid, since))
        per_day = {str(r["d"])[:10]: int(r["n"]) for r in cur.fetchall()}
        days = [since + timedelta(days=i) for i in range(14)]
        out["days"] = _bars([{"label": d.strftime("%d %b"), "n": per_day.get(d.strftime("%Y-%m-%d"), 0)} for d in days])
        cur.execute("SELECT HOUR(created_at) AS h, COUNT(*) AS n FROM incidents WHERE user_id=%s GROUP BY HOUR(created_at)", (uid,))
        per_hour = {int(r["h"]): int(r["n"]) for r in cur.fetchall()}
        out["hours"] = _bars([{"label": f"{h:02d}", "n": per_hour.get(h, 0)} for h in range(24)])
        cur.close()
    except Exception:
        app.logger.exception("Could not build the dashboard charts")
    finally:
        conn.close()
    return out

@app.route("/dashboard")
@login_required
def dashboard():
    user = current_user()
    incidents = []
    camera_count = 0
    conn = get_connection()
    if conn is not None:
        try:
            cur = conn.cursor(dictionary=True)
            cur.execute("SELECT COUNT(*) AS n FROM incidents WHERE user_id=%s", (session["user_id"],))
            incident_count = cur.fetchone()["n"]
            cur.execute("SELECT COUNT(*) AS n FROM cameras WHERE user_id=%s", (session["user_id"],))
            camera_count = cur.fetchone()["n"]
            cur.execute("SELECT * FROM incidents WHERE user_id=%s ORDER BY created_at DESC LIMIT 5", (session["user_id"],))
            incidents = cur.fetchall()
            cur.close()
        finally:
            conn.close()
    else:
        incident_count = 0
    return render_template("dashboard.html", user=user, incidents=incidents, incident_count=incident_count, camera_count=camera_count,
                           charts=dashboard_charts(session["user_id"]))

@app.route("/monitor")
@login_required
def monitor():
    conn = get_connection()
    cameras = []
    if conn is not None:
        try:
            cur = conn.cursor(dictionary=True)
            cur.execute("SELECT * FROM cameras WHERE user_id=%s ORDER BY created_at DESC", (session["user_id"],))
            cameras = cur.fetchall()
            cur.close()
        finally:
            conn.close()
    return render_template("monitor.html", user=current_user(), cameras=cameras)

# ---------------------------------------------------------------------------
# VIDEO ANALYSIS (fast): jumps to a few evenly spaced frames instead of reading the whole
# video, uses smaller frames, and stops early once an intruder is confirmed.
# ---------------------------------------------------------------------------
VIDEO_SAMPLES = 10               # frames analysed per video, spread evenly across it
STOP_AFTER_INTRUDER_FRAMES = 2   # stop early once an intruder is seen in this many frames
VIDEO_TIME_BUDGET = 45           # seconds: after this, finish with the frames analysed so far

def process_video(saved_path, saved_name, safe_name, uid):
    model = get_detector()
    cap = cv2.VideoCapture(str(saved_path))
    if not cap.isOpened():
        raise ValueError("The video could not be opened. Try MP4 (H.264) or AVI.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total > 0:
        n = min(VIDEO_SAMPLES, total)
        indices = [int((i + 0.5) * total / n) for i in range(n)]
    else:
        indices = [int(i * fps) for i in range(VIDEO_SAMPLES)]
    checked, intruder_frames, best_score = 0, 0, -1.0
    best_annotated, best_dets, seen, all_intr = None, [], {}, []
    t_start = time.time()
    print(f"[video] {safe_name}: {total} frames, {fps:.0f} fps, analysing up to {len(indices)} frames", flush=True)
    for idx in indices:
        if checked >= 1 and time.time() - t_start > VIDEO_TIME_BUDGET:
            print("[video] time budget reached, finishing with frames analysed so far", flush=True)
            break
        t_frame = time.time()
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)        # jump straight to the frame (no decoding in between)
        ok, frame = cap.read()
        if not ok:
            continue
        t_read = time.time() - t_frame
        frame = shrink(frame, 640)
        detections, annotated = model.detect(frame)
        checked += 1
        print(f"[video] frame {checked}: seek+read {t_read:.1f}s, detect {time.time() - t_frame - t_read:.1f}s, {len(detections)} animals", flush=True)
        intr = classify_intrusions(detections)
        for d in detections:
            if d["animal"] not in seen or d["confidence"] > seen[d["animal"]]["confidence"]:
                seen[d["animal"]] = d
        score = sum(d["confidence"] for d in intr) + 0.01 * len(detections)
        if score >= best_score:                      # keep the most informative frame to display
            best_score, best_annotated, best_dets = score, annotated, detections
        for d in intr:
            rec = dict(d)
            rec["frame_second"] = round(idx / fps, 1)
            all_intr.append(rec)
        if intr:
            intruder_frames += 1
            if intruder_frames >= STOP_AFTER_INTRUDER_FRAMES:
                break                                # intruder confirmed, no need to scan the rest
    cap.release()
    if best_annotated is None:
        raise ValueError("No readable video frames were found.")
    result_name = f"result_{Path(saved_name).stem}.jpg"
    cv2.imwrite(str(UPLOAD_DIR / result_name), best_annotated)
    unique = {}
    for d in all_intr:                               # one record per species per video
        if d["animal"] not in unique or d["confidence"] > unique[d["animal"]]["confidence"]:
            unique[d["animal"]] = d
    intrusions = list(unique.values())
    log_incidents(uid, intrusions, safe_name, "demo", result_name)
    if intrusions:
        trigger_alarm()
        notify_intrusion(UPLOAD_DIR / result_name, intrusions, safe_name, **alert_kwargs(uid))
    shown = {}                                       # summary table = what is drawn on the shown frame
    for d in best_dets:
        if d["animal"] not in shown or d["confidence"] > shown[d["animal"]]["confidence"]:
            shown[d["animal"]] = d
    return dict(filename=safe_name, result_name=result_name, media_type="video",
                detections=list(shown.values()), intrusions=intrusions, frames_checked=checked)

@app.route("/analyze", methods=["POST"])
@login_required
def analyze():
    upload = request.files.get("media")
    if not upload or not upload.filename:
        flash("Choose an image or video first.", "warning")
        return redirect(url_for("monitor"))
    if not allowed_file(upload.filename):
        flash("Supported formats: JPG, PNG, WEBP, BMP, MP4, AVI, MOV and MKV.", "danger")
        return redirect(url_for("monitor"))
    safe_name = secure_filename(upload.filename)
    saved_name = f"{uuid.uuid4().hex}_{safe_name}"
    saved_path = UPLOAD_DIR / saved_name
    upload.save(saved_path)
    ext = saved_path.suffix.lower()
    try:
        if ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            model = get_detector()
            image = cv2.imread(str(saved_path))
            if image is None:
                raise ValueError("The image could not be read.")
            image = shrink(image, 1280)
            detections, annotated = model.detect(image)
            result_name = f"result_{Path(saved_name).stem}.jpg"
            cv2.imwrite(str(UPLOAD_DIR / result_name), annotated)
            intrusions = log_incidents(session["user_id"], detections, safe_name, "demo", result_name)
            if intrusions:
                trigger_alarm()
                notify_intrusion(UPLOAD_DIR / result_name, intrusions, safe_name, **alert_kwargs(session["user_id"]))
            return render_template("result.html", user=current_user(), filename=safe_name,
                result_name=result_name, media_type="image", detections=detections,
                intrusions=intrusions, frames_checked=1)
        ctx = process_video(saved_path, saved_name, safe_name, session["user_id"])
        return render_template("result.html", user=current_user(), **ctx)
    except Exception as exc:
        app.logger.exception("Media analysis failed")
        flash(f"Analysis failed: {exc}", "danger")
        return redirect(url_for("monitor"))

@app.route("/uploads/<path:filename>")
@login_required
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)

CAMERA_TYPES = ["IP Camera", "CCTV / NVR", "USB Camera", "IR Night Vision Camera"]

def clean_stream_url(text):
    """A path pasted with Windows 'Copy as path' has quote marks around it: remove them."""
    return (text or "").strip().strip('"').strip("'").strip()

@app.route("/cameras", methods=["GET", "POST"])
@login_required
def cameras():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        location = request.form.get("location", "").strip()
        stream_url = clean_stream_url(request.form.get("stream_url", ""))
        camera_type = request.form.get("camera_type", "IP Camera")
        if not name or not stream_url:
            flash("Camera name and stream URL are required.", "warning")
        else:
            conn = get_connection()
            if conn is None:
                flash("MySQL is not connected.", "danger")
            else:
                try:
                    cur = conn.cursor()
                    cur.execute("INSERT INTO cameras (user_id,name,location,stream_url,camera_type,created_at) VALUES (%s,%s,%s,%s,%s,%s)",
                        (session["user_id"], name, location, stream_url, camera_type, datetime.now()))
                    conn.commit()
                    _CAM_CACHE.pop(session["user_id"], None)
                    flash("Camera saved. It now appears in the Control room.", "success")
                except Exception:
                    app.logger.exception("Camera save failed")
                    flash("Could not save camera. Check the database setup.", "danger")
                finally:
                    conn.close()
        return redirect(url_for("cameras"))
    conn = get_connection()
    items = []
    if conn is not None:
        try:
            cur = conn.cursor(dictionary=True)
            cur.execute("SELECT * FROM cameras WHERE user_id=%s ORDER BY created_at DESC", (session["user_id"],))
            items = cur.fetchall()
            cur.close()
        finally:
            conn.close()
    return render_template("cameras.html", user=current_user(), cameras=items)

@app.route("/cameras/edit/<int:camera_id>", methods=["GET", "POST"])
@login_required
def edit_camera(camera_id):
    uid = session["user_id"]
    conn = get_connection()
    if conn is None:
        flash("MySQL is not connected.", "danger")
        return redirect(url_for("cameras"))
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT id, name, location, stream_url, camera_type FROM cameras WHERE id=%s AND user_id=%s", (camera_id, uid))
        cam = cur.fetchone()
        cur.close()
        if not cam:
            flash("That camera was not found.", "warning")
            return redirect(url_for("cameras"))
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            location = request.form.get("location", "").strip()
            stream_url = clean_stream_url(request.form.get("stream_url", ""))
            camera_type = request.form.get("camera_type", cam["camera_type"] or "IP Camera")
            if camera_type not in CAMERA_TYPES:
                camera_type = cam["camera_type"] or "IP Camera"
            if not name or not stream_url:
                flash("Camera name and stream URL are required.", "warning")
                cam.update(name=name, location=location, stream_url=stream_url, camera_type=camera_type)
            else:
                cur = conn.cursor()
                cur.execute("UPDATE cameras SET name=%s, location=%s, stream_url=%s, camera_type=%s WHERE id=%s AND user_id=%s",
                            (name, location, stream_url, camera_type, camera_id, uid))
                conn.commit()
                cur.close()
                _CAM_CACHE.pop(uid, None)
                old = WORKERS.pop(f"cam{camera_id}", None)      # forget the old link: it starts again with the new one
                if old is not None:
                    try:
                        old.stop()
                    except Exception:
                        app.logger.exception("Could not stop the old camera")
                flash("Camera updated. Open the Control room and it will start with the new details.", "success")
                return redirect(url_for("cameras"))
    except Exception:
        app.logger.exception("Camera edit failed")
        flash("Could not save the changes. Check the database setup.", "danger")
        return redirect(url_for("cameras"))
    finally:
        conn.close()
    return render_template("camera_edit.html", cam=cam, types=CAMERA_TYPES)

@app.route("/cameras/delete/<int:camera_id>", methods=["POST"])
@login_required
def delete_camera(camera_id):
    conn = get_connection()
    if conn:
        try:
            cur = conn.cursor()
            cur.execute("DELETE FROM cameras WHERE id=%s AND user_id=%s", (camera_id, session["user_id"]))
            conn.commit()
            _CAM_CACHE.pop(session["user_id"], None)
        finally:
            conn.close()
    flash("Camera entry removed.", "success")
    return redirect(url_for("cameras"))

def _incident_filters(uid, args):
    """WHERE text (built only from fixed pieces) and its parameters, from the filter form."""
    where, params = ["user_id=%s"], [uid]
    animal = args.get("animal", "").strip()
    if animal:
        where.append("animal=%s"); params.append(animal)
    source = args.get("source", "").strip()
    if source:
        where.append("source_name LIKE %s"); params.append(f"%{source}%")
    if args.get("status", "").strip() in ("Active", "Resolved"):
        where.append("incident_status=%s"); params.append(args.get("status").strip())
    for key, op in (("date_from", ">="), ("date_to", "<")):
        raw = args.get(key, "").strip()
        if raw:
            try:
                day = datetime.strptime(raw, "%Y-%m-%d")
                if key == "date_to":
                    day += timedelta(days=1)
                where.append(f"created_at {op} %s"); params.append(day)
            except ValueError:
                pass
    return " AND ".join(where), tuple(params)

@app.route("/incidents")
@login_required
def incidents():
    uid = session["user_id"]
    where, params = _incident_filters(uid, request.args)
    items, animals, counts = [], [], {"Active": 0, "Resolved": 0}
    conn = get_connection()
    if conn:
        try:
            cur = conn.cursor(dictionary=True)
            cur.execute(f"SELECT * FROM incidents WHERE {where} ORDER BY created_at DESC, id DESC LIMIT 200", params)
            items = cur.fetchall()
            cur.execute(f"SELECT incident_status AS s, COUNT(*) AS n FROM incidents WHERE {where} GROUP BY incident_status", params)
            for r in cur.fetchall():
                counts[r["s"] or "Active"] = int(r["n"])
            cur.execute("SELECT DISTINCT animal FROM incidents WHERE user_id=%s ORDER BY animal", (uid,))
            animals = [r["animal"] for r in cur.fetchall()]
            cur.close()
        finally:
            conn.close()
    return render_template("incidents.html", user=current_user(), incidents=items, animals=animals, counts=counts, f=request.args)

@app.route("/incidents/export.csv")
@login_required
def incidents_export():
    where, params = _incident_filters(session["user_id"], request.args)
    rows = []
    conn = get_connection()
    if conn:
        try:
            cur = conn.cursor(dictionary=True)
            cur.execute(f"SELECT * FROM incidents WHERE {where} ORDER BY created_at DESC, id DESC", params)
            rows = cur.fetchall()
            cur.close()
        finally:
            conn.close()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "time", "animal", "confidence_percent", "source", "source_type", "status", "resolved_at", "photo"])
    for r in rows:
        w.writerow([r["id"], r["created_at"], r["animal"], round(float(r["confidence"]) * 100), r["source_name"], r["source_type"],
                    r["incident_status"], r.get("resolved_at") or "", r.get("image_name") or ""])
    return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=incidents.csv"})

@app.route("/incidents/<int:iid>/status", methods=["POST"])
@login_required
def incident_status(iid):
    resolved = request.form.get("action") == "resolve"
    conn = get_connection()
    if conn:
        try:
            cur = conn.cursor()
            cur.execute("UPDATE incidents SET incident_status=%s, resolved_at=%s WHERE id=%s AND user_id=%s",
                        ("Resolved" if resolved else "Active", datetime.now() if resolved else None, iid, session["user_id"]))
            conn.commit()
            cur.close()
        finally:
            conn.close()
    return redirect(request.referrer or url_for("incidents"))

@app.route("/incidents/<int:iid>/delete", methods=["POST"])
@login_required
def incident_delete(iid):
    conn = get_connection()
    if conn:
        try:
            cur = conn.cursor()
            cur.execute("DELETE FROM incidents WHERE id=%s AND user_id=%s", (iid, session["user_id"]))
            conn.commit()
            cur.close()
        finally:
            conn.close()
        flash("Incident deleted.", "success")
    return redirect(request.referrer or url_for("incidents"))


# ---------------------------------------------------------------------------
# LIVE CAMERA MONITOR
# Sources: the laptop webcam, or any .mp4 placed in the demo_videos folder, which plays
# on a loop like a farm CCTV camera. An IP/RTSP camera can be used by setting the
# CAMERA_SOURCE environment variable (e.g. rtsp://user:pass@192.168.1.64:554/stream1).
# ---------------------------------------------------------------------------
DEMO_DIR = BASE_DIR / "demo_videos"
DEMO_DIR.mkdir(exist_ok=True)
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}

def list_demo_videos():
    names = [p.name for p in DEMO_DIR.iterdir() if p.suffix.lower() in VIDEO_EXT]
    return sorted(names, key=lambda n: (not n.lower().startswith("farm_camera"), n.lower()))   # farm_camera videos first

def resolve_source(choice):
    """Return (source_for_opencv, is_file). Only files inside demo_videos are allowed."""
    if choice and choice in list_demo_videos():
        return str(DEMO_DIR / choice), True
    env = os.environ.get("CAMERA_SOURCE", "").strip()
    if choice == "ipcam" and env:
        return (int(env) if env.isdigit() else env), False
    return 0, False                                  # default: laptop webcam

_last_alert = {"t": 0.0}

def gen_frames(uid, choice):
    from animal_detection import AnimalDetector
    src, is_file = resolve_source(choice)
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if (src == 0 and os.name == "nt") else cv2.VideoCapture(src)
    fps = (cap.get(cv2.CAP_PROP_FPS) or 25) if is_file else 25
    model = get_detector()
    n, last, active, miss = 0, [], False, 0
    try:
        while True:
            t0 = time.time()
            ok, frame = cap.read()
            if not ok:
                if is_file:                          # loop the video like a continuous camera
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    last = []
                    ok, frame = cap.read()
                if not ok:
                    break
            frame = cv2.resize(frame, (960, int(frame.shape[0] * 960 / frame.shape[1])))
            if n % 5 == 0:                           # detect every 5th frame to keep it smooth
                last, _ = model.detect(frame)
                intr = classify_intrusions(last)
                names = {d["animal"] for d in last}
                if intr:
                    miss = 0
                    if not active:                   # a new intruder just appeared
                        active = True
                        snap = frame.copy()          # photo with boxes, for the incident record and the phone alert
                        for d in last:
                            AnimalDetector._draw(snap, d["animal"], d["confidence"], tuple(d["box"]))
                        snap_name = f"alert_{int(time.time())}_live.jpg"
                        cv2.imwrite(str(UPLOAD_DIR / snap_name), snap)
                        if time.time() - _last_alert["t"] > 15:
                            _last_alert["t"] = time.time()
                            try:
                                log_incidents(uid, last, "Live camera", "camera", snap_name)
                            except Exception:
                                app.logger.exception("Could not log live-camera incident")
                        trigger_alarm()              # keeps beeping until stopped
                        notify_intrusion(snap, intr, "Live camera", **alert_kwargs(uid))
                else:
                    miss += 1
                    if active and miss >= 6:         # intruder has left the view
                        active = False
                        stop_alarm()
                _live_state["state"] = "intrusion" if active else ("human" if "person" in names else ("livestock" if names & LIVESTOCK_SET else "none"))
            n += 1
            for d in last:                           # redraw latest boxes on every frame
                AnimalDetector._draw(frame, d["animal"], d["confidence"], tuple(d["box"]))
            ok, buf = cv2.imencode(".jpg", frame)
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            if is_file:                              # keep video at normal speed
                time.sleep(max(0, 1.0 / fps - (time.time() - t0)))
    finally:
        _live_state["state"] = "none"
        if active:
            stop_alarm()
        cap.release()

@app.route("/camera_frame/<cam_id>")
@login_required
def camera_frame(cam_id):
    """The newest picture of a Control room camera. The page asks for it again and again, so it always
    shows the latest picture and never falls behind, however busy the browser or the computer is."""
    w = WORKERS.get(cam_id)
    if not w or not w.jpeg:
        return ("", 204)
    return Response(w.jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

@app.route("/stop_alarm", methods=["POST"])
@login_required
def stop_alarm_route():
    stop_alarm()
    return ("", 204)

@app.route("/camera_status")
@login_required
def camera_status():
    return jsonify(_live_state)

@app.route("/video_feed")
@login_required
def video_feed():
    return Response(gen_frames(session["user_id"], request.args.get("src", "")),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/webcam")
@login_required
def webcam_page():
    src = request.args.get("src", "")
    return render_template("webcam.html", user=current_user(), videos=list_demo_videos(),
                           src=src, has_ipcam=bool(os.environ.get("CAMERA_SOURCE", "").strip()))

# ---------------------------------------------------------------------------
# CONTROL ROOM: always-on monitoring of several cameras with a live alert feed
# ---------------------------------------------------------------------------
WORKERS = {}
EVENTS = deque(maxlen=30)
MAX_START_ALL = 4     # "Start all" starts this many cameras (a laptop CPU cannot analyse many at once)
MAX_RUNNING = 4       # never more than this many cameras at the same time

_CAM_CACHE = {}

def saved_cameras(uid):
    """The farmer's saved cameras (Cameras page) as Control room cameras. Cached for a few seconds."""
    hit = _CAM_CACHE.get(uid)
    if hit and time.time() - hit[0] < 5:
        return hit[1]
    rows, cams = [], []
    conn = get_connection()
    if conn is not None:
        try:
            cur = conn.cursor(dictionary=True)
            cur.execute("SELECT id, name, location, stream_url, camera_type FROM cameras WHERE user_id=%s ORDER BY id", (uid,))
            rows = cur.fetchall()
            cur.close()
        except Exception:
            app.logger.exception("Could not read the saved cameras")
        finally:
            conn.close()
    for r in rows:
        url = (r["stream_url"] or "").strip()
        src = int(url) if url.isdigit() else url
        cams.append({"id": f"cam{r['id']}", "name": r["name"],
                     "detail": f"{r['camera_type'] or 'Camera'} · {r['location'] or 'saved camera'}",
                     "source": src, "is_file": isinstance(src, str) and os.path.isfile(src)})
    _CAM_CACHE[uid] = (time.time(), cams)
    return cams

def control_cameras(uid=None):
    uid = uid or session.get("user_id")
    cams = list(saved_cameras(uid)) if uid else []        # saved cameras first, then the demo videos
    for i, v in enumerate(list_demo_videos()[:4], 1):
        cams.append({"id": f"video{i}", "name": f"Farm Camera {i}", "detail": v,
                     "source": str(DEMO_DIR / v), "is_file": True})
    env = os.environ.get("CAMERA_SOURCE", "").strip()
    if env:
        cams.append({"id": "ipcam", "name": "Field IP Camera", "detail": "network camera",
                     "source": int(env) if env.isdigit() else env, "is_file": False})
    cams.append({"id": "webcam", "name": "Laptop Webcam", "detail": "built-in camera",
                 "source": 0, "is_file": False})
    return cams

def handle_intrusion(worker, intr, snap):
    name = worker.cam["name"]
    snap_name = f"alert_{int(time.time())}_{worker.cam['id']}.jpg"
    cv2.imwrite(str(UPLOAD_DIR / snap_name), snap)
    try:
        log_incidents(worker.uid, intr, name, "camera", snap_name)
    except Exception:
        app.logger.exception("Could not log control-room incident")
    notify_intrusion(snap, intr, name, **alert_kwargs(worker.uid))
    EVENTS.appendleft({"time": datetime.now().strftime("%I:%M:%S %p"), "camera": name,
                       "animals": ", ".join(sorted({d["animal"] for d in intr})), "image": snap_name, "kind": "intrusion",
                       "tip": short_tip(sorted({d["animal"] for d in intr})[0])})

def handle_active(worker):
    """An intruder is in view of this camera: the siren beeps."""
    trigger_alarm()

def handle_clear(worker):
    """The intruder left the view: the siren stops, unless another camera still has an intruder."""
    if not any(w.active for w in WORKERS.values() if w is not worker and w.running):
        stop_alarm()

def handle_escalation(worker, seconds):
    """The intruder is still in view after the set time: warn loudly and tell the farmer to call the forest department."""
    st = get_settings(worker.uid)
    mins = max(1, round(seconds / 60)) if seconds >= 60 else None
    how_long = f"{mins} min" if mins else f"{seconds} s"
    trigger_alarm()                                   # sound the siren again, because the first alert did not work
    EVENTS.appendleft({"time": datetime.now().strftime("%I:%M:%S %p"), "camera": worker.cam["name"],
                       "animals": "", "image": None, "kind": "escalation",
                       "text": f"Intruder still in view after {how_long}. Call the Forest Department: {st['forest_helpline']}"})
    notify_text(f"ESCALATION at {worker.cam['name']}: the intruder is still in view after {how_long}. "
                f"Stay indoors and call the Forest Department: {st['forest_helpline']}", parse_chat_ids(st["telegram_chat_ids"]))

def get_worker(cam, uid=None):
    w = WORKERS.get(cam["id"])
    if w is None:
        from animal_detection import AnimalDetector
        w = CameraWorker(cam, uid or session["user_id"], get_detector, AnimalDetector._draw,
                         classify_intrusions, LIVESTOCK_SET, handle_intrusion,
                         on_escalation=handle_escalation,
                         escalation_fn=lambda wk: get_settings(wk.uid)["escalation_seconds"],
                         on_active=handle_active, on_clear=handle_clear)
        WORKERS[cam["id"]] = w
    return w

def stop_cameras_of(uid):
    """Stop every camera that belongs to this farmer (including the laptop webcam)."""
    stopped = False
    for w in list(WORKERS.values()):
        if w.running and w.uid == uid:
            w.stop()
            stopped = True
    if stopped and not any(x.active for x in WORKERS.values() if x.running):
        stop_alarm()                                  # no camera is left to show an intruder

@app.route("/control_room")
@login_required
def control_room():
    # The cameras do NOT start by themselves: press Start on a tile (or Start all cameras) to run the ones you want.
    return render_template("control_room.html", user=current_user(), cams=control_cameras())

# Going to any other page stops the cameras.
LEAVE_CONTROL_ROOM = {"index", "dashboard", "monitor", "cameras", "incidents", "sensors_page", "settings",
                      "safety_guide_page", "goodbye", "logout"}

@app.before_request
def stop_cameras_when_leaving():
    if request.endpoint not in LEAVE_CONTROL_ROOM or (request.method != "GET" and request.endpoint != "logout"):
        return
    uid = session.get("user_id")
    if not uid or not any(w.running and w.uid == uid for w in WORKERS.values()):
        return
    try:
        stop_cameras_of(uid)
    except Exception:
        app.logger.exception("Could not stop the cameras")

@app.route("/control_action", methods=["POST"])
@login_required
def control_action():
    data = request.get_json(silent=True) or {}
    action, target = data.get("action"), data.get("id")
    cams = control_cameras()
    # "Start all" skips the laptop webcam (start it from its own tile); "Stop all" stops everything
    chosen = ([c for c in cams if c["id"] != "webcam" or action == "stop"] if target == "all"
              else [c for c in cams if c["id"] == target])
    message = ""
    if action == "start" and target == "all" and len(chosen) > MAX_START_ALL:
        chosen = chosen[:MAX_START_ALL]
        message = f"Started {MAX_START_ALL} cameras (a laptop CPU shares its power between the cameras). Start more one by one if you want."
    for cam in chosen:
        w = get_worker(cam)
        w.uid = session["user_id"]
        if action == "start":
            if not w.running and sum(1 for x in WORKERS.values() if x.running) >= MAX_RUNNING:
                message = f"Only {MAX_RUNNING} cameras can run at once. Stop one first."
                break
            w.start()
        elif action == "stop":
            w.stop()
    if action == "stop" and not any(x.active for x in WORKERS.values() if x.running):
        stop_alarm()                                  # no camera still has an intruder in view
    return jsonify(ok=True, message=message)

@app.route("/sensor_dismiss", methods=["POST"])
@login_required
def sensor_dismiss():
    """The 'Dismiss warning' button: clears this farmer's early-warning banner and stops the siren if no intruder is in view."""
    uid = session["user_id"]
    for sid, info in list(SENSOR_INFO.items()):
        if info["uid"] == uid:
            SENSOR_LAST.pop(sid, None)
    if not any(x.active for x in WORKERS.values() if x.running):
        stop_alarm()
    return jsonify(ok=True)

@app.route("/control_status")
@login_required
def control_status():
    cams = []
    for c in control_cameras():
        w = WORKERS.get(c["id"])
        cams.append({"id": c["id"], "running": bool(w and w.running),
                     "state": w.state if w else "offline", "error": (w.error if w else ""),
                     "intrusion_seconds": (w.intrusion_seconds() if w else 0)})
    overall = "intrusion" if any(c["state"] == "intrusion" for c in cams) else \
              ("human" if any(c["state"] == "person" for c in cams) else
               ("livestock" if any(c["state"] == "livestock" for c in cams) else ""))
    st = get_settings(session["user_id"])
    now = time.time()
    sensors = [{"name": i["name"], "zone": i["zone"], "seconds_ago": int(now - SENSOR_LAST[sid])}
               for sid, i in SENSOR_INFO.items() if i["uid"] == session["user_id"] and now - SENSOR_LAST.get(sid, 0) <= 60]
    return jsonify(cameras=cams, events=list(EVENTS)[:12], overall=overall, sensors=sensors,
                   forest_helpline=st["forest_helpline"], forest_tel=tel_number(st["forest_helpline"]),
                   escalation_seconds=st["escalation_seconds"])

@app.route("/camera_stream/<cam_id>")
@login_required
def camera_stream(cam_id):
    w = WORKERS.get(cam_id)
    if not w:
        return ("", 404)
    def gen():
        last = None
        while w.running:
            j = w.jpeg
            if j is not None and j is not last:
                last = j
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n"
            time.sleep(0.05)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

# ---------------------------------------------------------------------------
# SENSORS: motion sensors at the fence send an early warning before the camera sees the animal
# ---------------------------------------------------------------------------
SENSOR_LAST, SENSOR_INFO, SENSOR_ALERTED = {}, {}, {}
SENSOR_MIN_GAP = 3            # seconds: repeated triggers inside this time are ignored
SENSOR_TELEGRAM_GAP = 120     # seconds between Telegram messages for the same sensor

def start_cameras_for(uid):
    """Wake the cameras (the first two demo/farm cameras) if none of this farmer's cameras is running."""
    if any(w.running and w.uid == uid for w in WORKERS.values()):
        return
    started = 0
    for cam in control_cameras(uid):
        if cam["id"] == "webcam":
            continue
        get_worker(cam, uid).start()
        started += 1
        if started >= MAX_START_ALL:
            break

def record_sensor_trigger(sensor):
    """Called when a sensor reports movement (from the API or from the Simulate button)."""
    now = time.time()
    if now - SENSOR_LAST.get(sensor["id"], 0) < SENSOR_MIN_GAP:
        return False
    SENSOR_LAST[sensor["id"]] = now
    SENSOR_INFO[sensor["id"]] = {"name": sensor["name"], "zone": sensor["zone"] or "", "uid": sensor["user_id"]}
    conn = get_connection()
    if conn is not None:
        try:
            cur = conn.cursor()
            cur.execute("INSERT INTO sensor_events (sensor_id, user_id, created_at) VALUES (%s,%s,%s)",
                        (sensor["id"], sensor["user_id"], datetime.now()))
            conn.commit()
            cur.close()
        except Exception:
            app.logger.exception("Could not store the sensor event")
        finally:
            conn.close()
    where = sensor["name"] + (f" ({sensor['zone']})" if sensor["zone"] else "")
    EVENTS.appendleft({"time": datetime.now().strftime("%I:%M:%S %p"), "camera": where, "animals": "", "image": None,
                       "kind": "sensor", "text": f"Early warning: movement detected by {where}. Check the cameras."})
    st = get_settings(sensor["user_id"])
    if now - SENSOR_ALERTED.get(sensor["id"], 0) >= SENSOR_TELEGRAM_GAP:
        SENSOR_ALERTED[sensor["id"]] = now
        notify_text(f"EARLY WARNING: movement detected by {where}. An animal may be approaching. Stay alert.",
                    parse_chat_ids(st["telegram_chat_ids"]))
    if st["auto_start_cameras"]:
        try:
            start_cameras_for(sensor["user_id"])
        except Exception:
            app.logger.exception("Could not start the cameras after the sensor trigger")
    return True

def find_sensor(**where):
    conn = get_connection()
    if conn is None:
        return None
    try:
        cur = conn.cursor(dictionary=True)
        if "key" in where:
            cur.execute("SELECT id, user_id, name, zone FROM sensors WHERE api_key=%s", (where["key"],))
        else:
            cur.execute("SELECT id, user_id, name, zone FROM sensors WHERE id=%s AND user_id=%s", (where["id"], where["uid"]))
        row = cur.fetchone()
        cur.close()
        return row
    finally:
        conn.close()

@app.route("/api/sensor_event", methods=["POST"])
def api_sensor_event():
    """Used by the sensor boards (no login: each sensor has its own secret key)."""
    data = request.get_json(silent=True) or {}
    key = str(data.get("key", "")).strip()
    sensor = find_sensor(key=key) if key else None
    if not sensor:
        return jsonify(ok=False, error="unknown key"), 401
    return jsonify(ok=True, counted=record_sensor_trigger(sensor))

@app.route("/sensors", methods=["GET", "POST"])
@login_required
def sensors_page():
    uid = session["user_id"]
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        zone = request.form.get("zone", "").strip()
        if not name:
            flash("Give the sensor a name, for example North fence sensor.", "warning")
        else:
            conn = get_connection()
            if conn is None:
                flash("MySQL is not connected.", "danger")
            else:
                try:
                    cur = conn.cursor()
                    cur.execute("INSERT INTO sensors (user_id, name, zone, api_key, created_at) VALUES (%s,%s,%s,%s,%s)",
                                (uid, name[:80], zone[:120], secrets.token_hex(16), datetime.now()))
                    conn.commit()
                    cur.close()
                    flash("Sensor added. Copy its key into the sensor board.", "success")
                except Exception:
                    app.logger.exception("Could not add the sensor")
                    flash("The sensor could not be added. Check the database.", "danger")
                finally:
                    conn.close()
        return redirect(url_for("sensors_page"))
    sensors, history = [], []
    conn = get_connection()
    if conn is not None:
        try:
            cur = conn.cursor(dictionary=True)
            cur.execute("SELECT id, name, zone, api_key, created_at FROM sensors WHERE user_id=%s ORDER BY created_at DESC", (uid,))
            sensors = cur.fetchall()
            cur.execute("""SELECT s.name AS name, e.created_at AS created_at FROM sensor_events e
                           JOIN sensors s ON s.id = e.sensor_id WHERE e.user_id=%s ORDER BY e.created_at DESC LIMIT 20""", (uid,))
            history = cur.fetchall()
            cur.close()
        except Exception:
            app.logger.exception("Could not read the sensors")
        finally:
            conn.close()
    now = time.time()
    for sensor in sensors:
        last = SENSOR_LAST.get(sensor["id"])
        sensor["last"] = f"{int(now - last)} s ago" if last else "no movement yet"
    return render_template("sensors.html", user=current_user(), sensors=sensors, history=history)

@app.route("/sensors/simulate/<int:sensor_id>", methods=["POST"])
@login_required
def sensor_simulate(sensor_id):
    sensor = find_sensor(id=sensor_id, uid=session["user_id"])
    if not sensor:
        flash("Sensor not found.", "danger")
    elif record_sensor_trigger(sensor):
        flash("Movement simulated. Look at the Control room for the early warning.", "success")
    else:
        flash("Ignored: the sensor was triggered a moment ago. Wait 3 seconds and try again.", "warning")
    return redirect(url_for("sensors_page"))

@app.route("/sensors/delete/<int:sensor_id>", methods=["POST"])
@login_required
def sensor_delete(sensor_id):
    conn = get_connection()
    if conn is not None:
        try:
            cur = conn.cursor()
            cur.execute("DELETE FROM sensors WHERE id=%s AND user_id=%s", (sensor_id, session["user_id"]))
            conn.commit()
            cur.close()
        finally:
            conn.close()
        flash("Sensor removed.", "success")
    return redirect(url_for("sensors_page"))


@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    uid = session["user_id"]
    if request.method == "POST":
        helpline = request.form.get("forest_helpline", "").strip()
        ids = parse_chat_ids(request.form.get("telegram_chat_ids", "").strip())
        siren_on = request.form.get("siren_on_url", "").strip()
        siren_off = request.form.get("siren_off_url", "").strip()
        try:
            seconds = int(request.form.get("escalation_seconds", "").strip())
        except ValueError:
            seconds = -1
        try:
            beat = int(request.form.get("heartbeat_minutes", "0").strip() or "0")
        except ValueError:
            beat = -1
        if not re.fullmatch(r"[0-9+\-\s]{3,20}", helpline):
            flash("Enter a valid phone number for the forest department (digits, +, - and spaces only).", "danger")
        elif not 10 <= seconds <= 3600:
            flash("Escalation time must be between 10 and 3600 seconds.", "danger")
        elif len(ids) > 5 or not all(re.fullmatch(r"-?[0-9]{5,20}", i) for i in ids):
            flash("Telegram chat ids must be numbers (a group id starts with a minus sign). You can save up to 5.", "danger")
        elif not 0 <= beat <= 1440:
            flash("The status message interval must be between 0 (off) and 1440 minutes.", "danger")
        elif any(u and not re.fullmatch(r"https?://[^\s]{4,240}", u) for u in (siren_on, siren_off)):
            flash("The siren addresses must start with http:// or https:// (or be left empty).", "danger")
        else:
            conn = get_connection()
            if conn is None:
                flash("MySQL is not connected, so the settings could not be saved.", "danger")
            else:
                try:
                    cur = conn.cursor()
                    cur.execute("""INSERT INTO user_settings (user_id, forest_helpline, escalation_seconds, telegram_chat_ids, heartbeat_minutes,
                                   auto_start_cameras, siren_on_url, siren_off_url, updated_at)
                                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                                   ON DUPLICATE KEY UPDATE forest_helpline=VALUES(forest_helpline),
                                   escalation_seconds=VALUES(escalation_seconds), telegram_chat_ids=VALUES(telegram_chat_ids),
                                   heartbeat_minutes=VALUES(heartbeat_minutes), auto_start_cameras=VALUES(auto_start_cameras),
                                   siren_on_url=VALUES(siren_on_url), siren_off_url=VALUES(siren_off_url),
                                   updated_at=VALUES(updated_at)""",
                                (uid, helpline, seconds, ", ".join(ids), beat, 1 if request.form.get("auto_start_cameras") else 0,
                                 siren_on, siren_off, datetime.now()))
                    conn.commit()
                    cur.close()
                    deterrence.set_siren_urls(siren_on, siren_off)
                    flash("Settings saved.", "success")
                except Exception:
                    app.logger.exception("Could not save settings")
                    flash("The settings could not be saved. Check the database.", "danger")
                finally:
                    conn.close()
        return redirect(url_for("settings"))
    return render_template("settings.html", user=current_user(), st=get_settings(uid),
                           questions=SECURITY_QUESTIONS, has_question=has_security_question(uid))

def has_security_question(uid):
    conn = get_connection()
    if conn is None or not ensure_account_columns():
        return False
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT security_question, security_answer_hash FROM users WHERE id=%s", (uid,))
        row = cur.fetchone()
        cur.close()
        return bool(row and row.get("security_question") and row.get("security_answer_hash"))
    except Exception:
        return False
    finally:
        conn.close()

@app.route("/settings/security", methods=["POST"])
@login_required
def settings_security():
    """Set or change the security question used by 'Forgot password' (asks for the current password first)."""
    current_pw = request.form.get("current_password", "")
    question = request.form.get("security_question", "").strip()
    answer = norm_answer(request.form.get("security_answer", ""))
    if question not in SECURITY_QUESTIONS or len(answer) < 3:
        flash("Choose a security question and type an answer (at least 3 characters).", "danger")
        return redirect(url_for("settings"))
    conn = get_connection()
    if conn is None or not ensure_account_columns():
        flash("MySQL is not connected, so the security question could not be saved.", "danger")
        return redirect(url_for("settings"))
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT password_hash FROM users WHERE id=%s", (session["user_id"],))
        row = cur.fetchone()
        cur.close()
        if not row or not check_password_hash(row["password_hash"], current_pw):
            flash("Your current password is not correct.", "danger")
        else:
            cur = conn.cursor()
            cur.execute("UPDATE users SET security_question=%s, security_answer_hash=%s WHERE id=%s",
                        (question, generate_password_hash(answer), session["user_id"]))
            conn.commit()
            cur.close()
            flash("Security question saved. You can now reset your password from the login page if you forget it.", "success")
    except Exception:
        app.logger.exception("Could not save the security question")
        flash("The security question could not be saved. Check the database.", "danger")
    finally:
        conn.close()
    return redirect(url_for("settings"))

@app.route("/settings/password", methods=["POST"])
@login_required
def settings_password():
    """Change the password: needs the current password, and the new one must follow the same rules as registration."""
    current_pw = request.form.get("current_password", "")
    new_pw = request.form.get("new_password", "")
    confirm = request.form.get("confirm_password", "")
    if not current_pw or not new_pw:
        flash("Type your current password and the new password.", "danger")
        return redirect(url_for("settings"))
    if new_pw != confirm:
        flash("The new password and its confirmation are not the same.", "danger")
        return redirect(url_for("settings"))
    problem = password_problem(new_pw)
    if problem:
        flash(problem, "danger")
        return redirect(url_for("settings"))
    if new_pw == current_pw:
        flash("The new password must be different from the current one.", "danger")
        return redirect(url_for("settings"))
    conn = get_connection()
    if conn is None:
        flash("MySQL is not connected, so the password could not be changed.", "danger")
        return redirect(url_for("settings"))
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT password_hash FROM users WHERE id=%s", (session["user_id"],))
        row = cur.fetchone()
        cur.close()
        if not row or not check_password_hash(row["password_hash"], current_pw):
            flash("Your current password is not correct.", "danger")
        else:
            cur = conn.cursor()
            cur.execute("UPDATE users SET password_hash=%s WHERE id=%s", (generate_password_hash(new_pw), session["user_id"]))
            conn.commit()
            cur.close()
            flash("Password changed. Use the new password the next time you log in.", "success")
    except Exception:
        app.logger.exception("Could not change the password")
        flash("The password could not be changed. Check the database.", "danger")
    finally:
        conn.close()
    return redirect(url_for("settings"))

@app.route("/settings/test_siren/<which>", methods=["POST"])
@login_required
def test_siren(which):
    ok, msg = deterrence.call_siren("SIREN_ON_URL" if which == "on" else "SIREN_OFF_URL")
    flash(f"Siren {'ON' if which == 'on' else 'OFF'}: {msg}.", "success" if ok else "danger")
    return redirect(url_for("settings"))

@app.route("/settings/test_telegram", methods=["POST"])
@login_required
def test_telegram():
    results = send_telegram_text("Test message from Smart Farm Protection. If you can read this, alerts will reach you.",
                                 chat_ids_of(session["user_id"]))
    sent = [cid for cid, ok, _ in results if ok]
    failed = [(cid, msg) for cid, ok, msg in results if not ok]
    if sent:
        flash(f"Test message sent to {len(sent)} chat(s).", "success")
    for cid, msg in failed:
        flash(f"Telegram failed{(' for ' + cid) if cid else ''}: {msg}", "danger")
    return redirect(url_for("settings"))

@app.route("/safety_guide")
@login_required
def safety_guide_page():
    return render_template("safety_guide.html", user=current_user(), g=safety_guide)

def heartbeat_targets():
    """Users who asked for status messages: [{'uid', 'chat_ids', 'minutes'}]"""
    conn = get_connection()
    if conn is None:
        return []
    out = []
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT user_id, telegram_chat_ids, heartbeat_minutes FROM user_settings WHERE heartbeat_minutes > 0")
        for r in cur.fetchall():
            ids = parse_chat_ids(r["telegram_chat_ids"] or "")
            if ids:
                out.append({"uid": r["user_id"], "chat_ids": ids, "minutes": int(r["heartbeat_minutes"])})
        cur.close()
    except Exception:
        pass
    finally:
        conn.close()
    return out

def status_text(uid):
    online = sum(1 for w in WORKERS.values() if w.running and w.uid == uid)
    alerts = sum(1 for e in EVENTS if e.get("kind") == "intrusion")
    return f"The farm system is running. Cameras watching: {online}. Intrusion alerts since the program started: {alerts}. Time: {datetime.now().strftime('%d %b, %I:%M %p')}."

@app.route("/health")
def health():
    return jsonify({"app": "ok", "database": "connected" if get_connection() else "not_connected"})

if __name__ == "__main__":
    try:
        init_db()
    except Exception:
        app.logger.exception("Database initialisation could not run. Import database.sql in phpMyAdmin.")
    try:
        ensure_account_columns()
    except Exception:
        app.logger.exception("Could not prepare the account security columns")
    try:
        if not os.environ.get("SMART_FARM_NO_SHRINK"):
            try:                                              # big videos make the Control room slow: shrink them once
                from shrink_videos import shrink_all
                print("Checking the Control room videos (big ones are shrunk once, the originals are kept)...")
                shrink_all(lambda *x: print(*x, flush=True), str(DEMO_DIR), str(BASE_DIR / "demo_videos_original"))
            except Exception:
                app.logger.exception("Could not check the videos")
        print("Loading detection models (first start can take a minute)...")
        get_detector()
        print("Warming up the models on your test pictures, so the first detection in the Control room is fast...")
        pics = sorted(str(p) for p in (BASE_DIR / "test_images").glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")) if (BASE_DIR / "test_images").exists() else []
        pics += [str(DEMO_DIR / n) for n in list_demo_videos()[:2]]       # and the first picture of the first videos
        get_detector().warm_up(pics)
        print("Models ready.")
    except Exception:
        app.logger.exception("Detector could not be preloaded")
    load_siren_settings()
    heartbeat.start(heartbeat_targets, status_text)
    host = os.environ.get("SMART_FARM_HOST", "127.0.0.1").strip() or "127.0.0.1"
    if host != "127.0.0.1":
        print(f"[network] The web application is reachable from other devices on this network ({host}:5000). "
              "Use a Wi-Fi network with a password, and read the Remote farm guide before opening it further.", flush=True)
    app.run(host=host, port=5000, debug=False)