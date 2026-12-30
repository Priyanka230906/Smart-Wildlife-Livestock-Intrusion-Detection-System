"""Always-on camera monitoring.

Each CameraWorker keeps watching one camera in the background (two threads):
  * a reader thread that plays the camera in REAL TIME (skipping frames if the computer falls
    behind, so the video never turns into slow motion) and draws the latest boxes
  * a detector thread that analyses the newest frame about once a second
When an intruder appears, on_intrusion() is called once (log, siren, Telegram, alert feed).
"""
import os, threading, time, traceback
import cv2
import numpy as np

STREAM_W = 640        # width of the picture sent to the browser and to the detector
STREAM_FPS = 12       # pictures per second sent to the browser (enough for monitoring, light on the CPU)
JPEG_QUALITY = 65
DETECT_PAUSE = 0.1    # short rest between detections so the video threads always get CPU time
HOLD_MAX = 120        # a video file waits at most this long (seconds) for the first detection before playing anyway
SCENE_CHANGE = 22     # average brightness change (0-255) that means the picture has been replaced by another one
STALE_DIFF = 26       # the picture now differs this much from the one the boxes were found on: the boxes are old, remove them
STATIC_DIFF = 5       # a picture that changed less than this since the last analysis does not need to be analysed again...
STATIC_REFRESH = 4.0  # ...but is looked at again at least this often (seconds)


class _FairTurn:
    """First come, first served. The cameras share ONE detector; this makes them take turns in order, so a second camera
    is never starved by the first and every camera analyses its newest picture (not one that waited in a queue)."""
    def __init__(self):
        self._cv, self._next, self._serving = threading.Condition(), 0, 0

    def __enter__(self):
        with self._cv:
            ticket = self._next
            self._next += 1
            while ticket != self._serving:
                self._cv.wait(0.5)
        return self

    def __exit__(self, *exc):
        with self._cv:
            self._serving += 1
            self._cv.notify_all()
        return False


_TURN = _FairTurn()
_BUSY = set()          # the cameras that are being analysed right now (more than one = a lighter picture size is used)


def cctv_overlay(img, name):
    """Camera name and a REC dot on a recorded video, like a real CCTV picture (no date or time). The black bars also cover
    any old date that is burned into some demo videos."""
    h, w = img.shape[:2]
    bar = max(20, h // 14)
    img[:bar] = (22, 26, 24)
    img[h - bar:] = (22, 26, 24)
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, max(0.42, bar / 44.0)
    ty = int(bar * 0.70)
    cv2.putText(img, str(name).upper(), (10, ty), font, scale, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.circle(img, (w - 58, bar // 2), max(4, bar // 6), (40, 40, 235), -1)
    cv2.putText(img, "REC", (w - 46, ty), font, scale, (240, 240, 240), 1, cv2.LINE_AA)
    return img


def _is_blank(frame):
    """A black or one-colour picture: a webcam that is still starting up, or whose lens is covered. Nothing to analyse."""
    tiny = cv2.resize(frame, (32, 18))
    return float(tiny.mean()) < 12 or float(tiny.std()) < 5


def _small(frame):
    """A tiny colour copy of a frame, used to notice that the whole picture has changed."""
    return cv2.resize(frame, (32, 18)).astype(np.int16)


class CameraWorker:
    def __init__(self, cam, uid, get_detector, draw, classify, livestock, on_intrusion,
                 on_escalation=None, escalation_fn=None, on_active=None, on_clear=None):
        self.on_active, self.on_clear, self.gen = on_active, on_clear, 0
        self.cam, self.uid = cam, uid
        self.get_detector, self.draw, self.classify = get_detector, draw, classify
        self.livestock, self.on_intrusion = livestock, on_intrusion
        self.on_escalation, self.escalation_fn = on_escalation, escalation_fn
        self.intrusion_since, self.escalated, self.escalate_after = None, False, 0
        self.boxes_ref, self.active_names, self.last_alert_names = None, set(), set()
        self.prev_small, self.scene_changed_at, self.cut_flag, self.last_log = None, 0.0, False, ""
        self.first_ready, self.started_at = False, 0.0
        self.running, self.state, self.error = False, "offline", ""
        self.jpeg, self.raw, self.boxes = None, None, []
        self.active, self.miss, self.last_alert = False, 0, 0.0
        self.pos, self.frames_out = 0, 0

    def start(self):
        if self.running:
            return
        self.gen += 1                                        # every start gets its own number; old threads see it and exit
        gen = self.gen
        self.running, self.state, self.error = True, "connecting", ""
        self.boxes, self.raw, self.jpeg, self.active, self.miss = [], None, None, False, 0
        self.pos, self.frames_out = 0, 0
        self.intrusion_since, self.escalated = None, False
        self.prev_small, self.boxes_ref, self.active_names, self.cut_flag, self.last_log = None, None, set(), False, ""
        self.first_ready, self.started_at = False, time.time()
        for label, fn in (("reader", self._read_loop), ("detector", self._detect_loop)):
            threading.Thread(target=self._guard, args=(fn, gen, label), name=f"{self.cam['id']}-{label}-{gen}", daemon=True).start()

    def stop(self):
        self.gen += 1                                        # tells the running threads to finish
        self.running, self.state, self.jpeg = False, "offline", None
        self.intrusion_since, self.escalated, self.active, self.active_names = None, False, False, set()

    def _alive(self, gen):
        return self.running and self.gen == gen

    def _guard(self, fn, gen, label):
        """Run a thread body; if it crashes, say so on the tile and in the terminal instead of dying silently."""
        try:
            fn(gen)
        except Exception as exc:
            traceback.print_exc()
            print(f"[monitor] {self.cam['name']}: the {label} stopped because of an error: {exc}", flush=True)
            if self.gen == gen:                              # a camera with a dead reader or detector is useless: stop it and say why
                self.error, self.state, self.running = f"The {label} stopped: {exc}", "error", False

    def _call(self, fn):
        if fn:
            try:
                fn(self)
            except Exception as exc:
                print("[monitor] handler error:", exc, flush=True)

    def _log(self, dets, secs):
        """One line in the terminal whenever what the camera sees changes: what, how sure, and how long it took."""
        label = ", ".join(f"{d['animal']} {round(d['confidence'] * 100)}%" for d in dets) or "nothing"
        if label == self.last_log:
            return
        self.last_log = label
        notes = [f"YOLO-World said {d['yolo']} {round(d['yolo_conf'] * 100)}%, CLIP corrected it to {d['animal']}"
                 for d in dets if d.get("yolo") and d["yolo"] != d["animal"]]
        print(f"[detect] {self.cam['name']}: {label}  ({secs:.1f} s)" + (f"   <- {'; '.join(notes)}" if notes else ""), flush=True)

    def intrusion_seconds(self):
        """How long the current intrusion has been in view (0 if there is none)."""
        return int(time.time() - self.intrusion_since) if (self.active and self.intrusion_since) else 0

    def _open(self):
        src = self.cam["source"]
        if src == 0 and os.name == "nt":
            return cv2.VideoCapture(src, cv2.CAP_DSHOW)
        return cv2.VideoCapture(src)

    def _read_loop(self, gen):
        cap = self._open()
        is_file = self.cam["is_file"]
        if not cap.isOpened():
            if self.gen == gen:
                self.error, self.running, self.state = "Could not open this camera", False, "error"
            return
        try:
            self._read_frames(gen, cap, is_file)
        finally:
            cap.release()

    def _read_frames(self, gen, cap, is_file):
        src_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 25
        if not src_fps or src_fps < 1 or src_fps > 120:
            src_fps = 25
        gap = 1.0 / STREAM_FPS
        gap_hold = 0.15
        if is_file:
            # A recorded video must not run away while the models do their very first (slow) detection:
            # show the first picture and wait until it has been analysed, then play from the start.
            ok, first = cap.read()
            if ok:
                h, w = first.shape[:2]
                if w != STREAM_W:
                    first = cv2.resize(first, (STREAM_W, int(h * STREAM_W / w)))
                self.state = "checking"
                print(f"[camera] {self.cam['name']}: analysing the first picture before the video starts...", flush=True)
                waited = time.time()
                while self._alive(gen) and not self.first_ready and time.time() - waited < HOLD_MAX:
                    self.raw = first.copy()
                    okj, bufj = cv2.imencode(".jpg", first, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                    if okj:
                        self.jpeg = bufj.tobytes()
                    time.sleep(gap_hold)
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.prev_small = None
        if not is_file:                                       # a webcam needs a moment: its first pictures are dark while it adjusts
            for _ in range(10):
                cap.read()
        t_start, pos, last_out, failures = time.time(), 0, 0.0, 0
        while self._alive(gen):
            t0 = time.time()
            if is_file:
                target = int((t0 - t_start) * src_fps)       # where the video should be by now
                if target - pos > src_fps * 1.0:             # a stall of more than a second: carry on from here,
                    t_start = t0 - pos / src_fps             # do not jump over pictures
                    target = pos
                skipped = 0
                while pos < target - 1 and skipped < 600:     # slightly behind: skip a few frames to stay in real time
                    if not cap.grab():
                        break
                    pos += 1
                    skipped += 1
            ok, frame = cap.read()
            pos += 1
            self.pos = pos
            if not ok:
                failures += 1
                if is_file and failures < 3:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)     # loop the clip like a continuous camera
                    t_start, pos, self.boxes = time.time(), 0, []
                    continue
                if not is_file:                              # network camera dropped: try again
                    self.state = "connecting"
                    cap.release()
                    time.sleep(2)
                    cap = self._open()
                    failures = 0
                    continue
                if self.gen == gen:
                    self.error, self.running, self.state = "Video could not be read", False, "error"
                break
            failures = 0
            if t0 - last_out < gap:                          # live cameras: read everything, send 12 per second
                continue
            last_out = t0
            h, w = frame.shape[:2]
            if w != STREAM_W:
                frame = cv2.resize(frame, (STREAM_W, int(h * STREAM_W / w)))
            blank = (not is_file) and _is_blank(frame)
            if blank:                                        # nothing to see yet: do not let the detector guess on a black picture
                self.raw, self.boxes = None, []
                if not self.active and self.state not in ("offline", "error"):
                    self.state = "connecting"
            else:
                self.raw = frame.copy()
            small = _small(frame)
            replaced = (not blank) and self.prev_small is not None and float(np.abs(small - self.prev_small).mean()) > SCENE_CHANGE
            old_boxes = (not blank) and bool(self.boxes) and self.boxes_ref is not None and float(np.abs(small - self.boxes_ref).mean()) > STALE_DIFF
            if replaced or old_boxes:
                # the whole picture was replaced (or no longer looks like the one the boxes belong to):
                # forget the old boxes and the old verdict until the new picture is checked
                self.boxes, self.scene_changed_at, self.cut_flag = [], time.time(), True
                if self.state not in ("offline", "connecting", "error"):
                    self.state = "checking"
            self.prev_small = small
            for d in list(self.boxes):
                self.draw(frame, d["animal"], d["confidence"], tuple(d["box"]))
            if is_file:
                cctv_overlay(frame, self.cam["name"])
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                self.jpeg = buf.tobytes()
                self.frames_out += 1
            if is_file:
                time.sleep(max(0.0, gap - (time.time() - t0)))

    def _detect_loop(self, gen):
        key = (self.cam["id"], gen)
        _BUSY.add(key)
        try:
            self._detect_loop_inner(gen)
        finally:
            _BUSY.discard(key)

    def _detect_loop_inner(self, gen):
        try:
            model = self.get_detector()
        except Exception as exc:
            if self.gen == gen:
                self.error, self.running, self.state = f"Detector not ready: {exc}", False, "error"
            return
        discards, last_err = 0, ""
        last_ref, last_done = None, 0.0
        while self._alive(gen):
            if self.raw is None:
                time.sleep(0.2)
                continue
            if (last_ref is not None and not self.cut_flag and time.time() - last_done < STATIC_REFRESH
                    and float(np.abs(_small(self.raw) - last_ref).mean()) < STATIC_DIFF):
                time.sleep(0.15)                             # the picture has not changed: nothing new to find, leave the CPU to the other cameras
                continue
            dets, err = None, None
            with _TURN:                                      # one camera at a time, in order; the newest picture is taken only now
                if not self._alive(gen):
                    break
                frame = self.raw
                if frame is None:
                    continue
                ref = _small(frame)
                t_taken = time.time()
                try:
                    dets, _ = model.detect(frame, fast=True, busy=len(_BUSY))   # lighter, quicker detection for live cameras
                except Exception as exc:
                    err = exc
            if err is not None:
                exc = err
                if str(exc) != last_err:                     # say it once in the terminal, and show it on the tile
                    last_err = str(exc)
                    traceback.print_exception(type(exc), exc, exc.__traceback__)
                    print(f"[detect] ERROR on {self.cam['name']}: {exc}", flush=True)
                self.error, self.state = f"Detection error: {exc}", "error"
                time.sleep(1)
                continue
            if not self._alive(gen):                         # stopped (or restarted) while detecting
                break
            if last_err:
                last_err, self.error = "", ""
            if self.scene_changed_at > t_taken and discards < 2:
                discards += 1                                # the picture changed while we were looking: look again at once
                continue
            discards = 0
            cut, self.cut_flag = self.cut_flag, False
            if not self.first_ready:
                self.first_ready = True
                print(f"[camera] {self.cam['name']}: first detection finished after {time.time() - self.started_at:.1f} s", flush=True)
            self._log(dets, time.time() - t_taken)
            self.boxes, self.boxes_ref = dets, ref
            last_ref, last_done = ref, time.time()
            intr = self.classify(dets)
            names = {d["animal"] for d in dets}
            if intr:
                self.miss = 0
                names_now = {d["animal"] for d in intr}
                new_species = names_now - self.active_names
                if not self.active or new_species:           # an intruder appeared, or a different kind of animal arrived
                    if not self.active:
                        self.active = True
                        self._call(self.on_active)               # the siren starts as soon as an intruder is in view
                        self.intrusion_since, self.escalated = time.time(), False
                        try:
                            self.escalate_after = int(self.escalation_fn(self)) if self.escalation_fn else 0
                        except Exception:
                            self.escalate_after = 0
                    self.active_names |= names_now
                    # the pause (against alert spam) applies only when it is the same animal as the last alert
                    if time.time() - self.last_alert > 20 or names_now != self.last_alert_names:
                        self.last_alert, self.last_alert_names = time.time(), names_now
                        snap = frame.copy()
                        for d in dets:
                            self.draw(snap, d["animal"], d["confidence"], tuple(d["box"]))
                        if self.cam["is_file"]:
                            cctv_overlay(snap, self.cam["name"])
                        try:
                            self.on_intrusion(self, intr, snap)
                        except Exception as exc:
                            print("[monitor] alert handler error:", exc, flush=True)
            else:
                self.miss += 1
                if self.active and (self.miss >= 2 or cut):  # intruder left the view (or the picture was replaced)
                    self.active = False
                    self.intrusion_since = None
                    self.active_names = set()
                    self._call(self.on_clear)                    # the intruder is gone: the siren can stop
            if self.active:
                self.state = "intrusion"
            elif "person" in names:                          # a human in view is always shown (light purple, no beep)
                self.state = "person"
            elif names & self.livestock:
                self.state = "livestock"
            else:
                self.state = "clear"
            # escalation: the intruder is still there after the set time, so the first alert did not work
            if (self.active and self.intrusion_since and not self.escalated and self.on_escalation
                    and self.escalate_after > 0 and time.time() - self.intrusion_since >= self.escalate_after):
                self.escalated = True
                try:
                    self.on_escalation(self, int(time.time() - self.intrusion_since))
                except Exception as exc:
                    print("[monitor] escalation handler error:", exc, flush=True)
            time.sleep(DETECT_PAUSE)