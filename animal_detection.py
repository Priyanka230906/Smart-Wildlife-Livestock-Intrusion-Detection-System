from pathlib import Path
import os, threading, time
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLOWorld

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"
WORLD_MODEL = MODEL_DIR / "yolov8s-worldv2.pt"

# Every animal the system knows must be in this list.
LIVESTOCK = ["cow", "buffalo", "goat", "sheep", "horse", "chicken",
             "camel", "donkey", "dog", "cat"]      # "pig" is left out on purpose: the AI mixes up pigs and wild boars, and a missed boar is the worse mistake
INTRUDERS = ["tiger", "leopard", "lion", "cheetah", "giraffe", "elephant", "zebra",
             "wolf", "fox", "hyena", "deer", "monkey", "wild boar", "crocodile"]
PEOPLE = ["person"]
CLASSES = LIVESTOCK + INTRUDERS + PEOPLE

# Descriptions used by the second-stage check (CLIP). Descriptive text separates look-alikes.
DESC = {
    "tiger": "a tiger, a big cat with orange fur and bold black stripes",
    "leopard": "a leopard, a big cat with golden yellow fur and black rosette spots",
    "cheetah": "a cheetah, a slim spotted cat with solid black dots and tear marks on its face",
    "lion": "a lion, a big cat with tan fur and a mane",
    "giraffe": "a giraffe, a very tall animal with a long neck and brown patches",
    "zebra": "a zebra with black and white stripes",
    "elephant": "an elephant with a trunk and big ears",
    "wild boar": "a wild boar or wild pig, a dark brown or black animal with coarse bristly hair, a long snout, tusks and a heavy body",
    "person": "a person, a human being: a face, head and shoulders, or a whole body, standing, sitting or walking",
    "cow": "a cow, a domestic farm cattle",
    "buffalo": "a water buffalo with curved horns",
    "goat": "a goat, a domestic farm goat",
    "sheep": "a sheep, a farm animal with a thick woolly white or cream coat",
    "dog": "a domestic dog",
    "cat": "a small domestic house cat",
}

MIN_CONF = {}      # optional per-animal minimum confidence, from "min_conf" in custom_animals.json (birds and small animals are often less sure)

# Animals added by the farmer WITHOUT any training: write them in custom_animals.json (see custom_animals.example.json).
# The detector knows them from their names (YOLO-World) and double-checks them with the descriptions (CLIP).
def _load_custom_animals():
    import json
    path = Path(__file__).resolve().parent / "custom_animals.json"
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        known = set(LIVESTOCK) | set(INTRUDERS) | set(PEOPLE)
        for key, target in (("livestock", LIVESTOCK), ("intruders", INTRUDERS)):
            for name in data.get(key, []):
                name = str(name).strip().lower()
                if name and name not in known:
                    target.append(name); known.add(name)
        DESC.update({str(k).strip().lower(): str(v) for k, v in data.get("descriptions", {}).items()})
        for k, v in data.get("min_conf", {}).items():
            try:
                MIN_CONF[str(k).strip().lower()] = max(0.25, min(0.9, float(v)))
            except (TypeError, ValueError):
                pass
        CLASSES[:] = LIVESTOCK + INTRUDERS + PEOPLE
        print(f"[custom] animals from custom_animals.json: {', '.join(data.get('livestock', []) + data.get('intruders', []))}", flush=True)
    except Exception as exc:
        print("[custom] custom_animals.json could not be read:", exc, flush=True)


_load_custom_animals()

CONF = 0.25          # YOLO-World detection threshold (lower = finds more animals)
SKIP_CLIP_ANIMALS = {"elephant", "giraffe", "zebra", "crocodile"}   # unmistakable shapes: no look-alikes to confuse them with
SKIP_CLIP_CONF = 0.80      # live Control room: when YOLO-World is this sure of one of these, the slow second check is skipped
CLIP_MIN = 0.40      # CLIP must be at least this sure to change YOLO's label
CLIP_MIN_INTRUDER = 0.30   # lower bar when YOLO says livestock but CLIP says intruder: a missed intruder is worse than a false alarm
INTRUDER_MIN_CONF = 0.55   # an intruder label below this confidence is ignored (avoids false alarms)
INTRUDER_SOFT_CONF = 0.40  # live Control room only: an intruder between this and INTRUDER_MIN_CONF is accepted
                           # when the SAME animal was also seen in the previous detection (two looks in a row)
SOFT_WINDOW = 4.0          # seconds within which the two looks must happen
PERSON_MIN_CONF = 0.45          # a 'person' weaker than this is ignored (a dark or empty picture must not count as a human)
CLIP_SKIP_INTRUDER_CONF = 0.80   # live Control room only: a wild animal YOLO-World is already this sure of skips the slow CLIP check
                                 # (set to 1.01 to give every animal the second check again)
CLIP_CACHE_SECS = 3.0      # live Control room only: an animal that has hardly moved keeps its last CLIP verdict this long
GREEN = (0, 200, 80)    # BGR
RED = (0, 0, 255)
PURPLE = (200, 30, 150)   # BGR purple for people


class AnimalDetector:
    def __init__(self):
        self.world = YOLOWorld(str(WORLD_MODEL) if WORLD_MODEL.exists() else "yolov8s-worldv2.pt")
        self.world.set_classes(CLASSES)
        self._lock = threading.Lock()
        cores = os.cpu_count() or 4
        self._threads_full, self._threads_fast = cores, max(2, (cores * 3) // 4)     # the live Control room may use 3/4 of the processor
        self._fast_size = 640            # picture size for the live Control room; warm_up() lowers it to 480 on a slow computer
        self.clip = None
        self._clip_cache, self._seen_intruders, self.last_rejected = [], [], []
        try:                                   # second-stage classifier; falls back if unavailable
            import torch, clip
            self._torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.clip, self.clip_pre = clip.load("ViT-B/32", device=self.device)
            tokens = clip.tokenize([DESC.get(c, f"a photo of a {c}") for c in CLASSES]).to(self.device)
            with torch.no_grad():
                f = self.clip.encode_text(tokens)
                self.text_feats = f / f.norm(dim=-1, keepdim=True)
        except Exception as exc:
            print("CLIP second-stage check not available, using YOLO labels only:", exc)
            self.clip = None

    def warm_up(self, image_paths=(), log=print):
        """Run the models on real pictures (the way the Control room uses them) so that the slow first-time work is
        done at start-up, not in front of the farmer. Also measures the speed of this computer: on a slow one the
        Control room uses a smaller picture size (480) so that detections stay quick."""
        import time
        import numpy as np
        VIDEO = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm")
        frames = []
        paths = list(image_paths)
        if len(paths) > 4:                                   # a few different pictures, spread over the list
            paths = [paths[i * (len(paths) - 1) // 3] for i in range(4)]
        for p in paths:
            if str(p).lower().endswith(VIDEO):               # a video: use its first picture
                cap = cv2.VideoCapture(str(p)); ok, img = cap.read(); cap.release()
                img = img if ok else None
            else:
                img = cv2.imread(str(p))
            if img is not None:
                h, w = img.shape[:2]
                frames.append((os.path.basename(str(p)), cv2.resize(img, (640, max(1, int(h * 640 / w))))))
        if not frames:
            frames = [("dummy picture", (np.random.default_rng(0).random((360, 640, 3)) * 255).astype("uint8"))]
        second = []
        for name, img in frames:
            for n in (1, 2):
                t0 = time.time()
                try:
                    dets, _ = self.detect(img, fast=True)
                    seen = ", ".join(f"{x['animal']} {round(x['confidence'] * 100)}%" for x in dets) or "nothing"
                except Exception as exc:
                    seen = f"error: {exc}"
                took = time.time() - t0
                if n == 2:
                    second.append(took)
                log(f"[warm-up] {name} (pass {n}): {seen}  ({took:.1f} s: finding animals {getattr(self, 't_yolo', 0):.1f} s + second check {getattr(self, 't_clip', 0):.1f} s)")
        try:
            self.detect(frames[0][1], fast=False)            # the upload page's path too
        except Exception:
            pass
        typical = sum(second) / len(second) if second else 0.0
        if typical > 1.6 and self._fast_size > 480:          # slow computer: lighter picture size, then warm that one up too
            self._fast_size = 480
            try:
                self.detect(frames[0][1], fast=True); self.detect(frames[0][1], fast=True)
            except Exception:
                pass
            log(f"[warm-up] this computer needs {typical:.1f} s per detection, so the Control room uses the lighter picture size (480).")
        else:
            log(f"[warm-up] a detection takes about {typical:.1f} s here: the Control room uses the full picture size ({self._fast_size}).")

    def _refine(self, frame, box):
        """Return (class_index, probability) from CLIP for the cropped animal, or None."""
        if self.clip is None:
            return None
        try:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = box
            px, py = int((x2 - x1) * 0.08), int((y2 - y1) * 0.08)
            x1, y1, x2, y2 = max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)
            if x2 - x1 < 20 or y2 - y1 < 20:
                return None
            crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            img = self.clip_pre(Image.fromarray(crop)).unsqueeze(0).to(self.device)
            with self._torch.no_grad():
                f = self.clip.encode_image(img)
                f = f / f.norm(dim=-1, keepdim=True)
                probs = (100.0 * f @ self.text_feats.T).softmax(dim=-1)[0]
            p, i = probs.max(dim=0)
            return int(i), float(p)
        except Exception:
            return None

    # ---- speed helpers (live Control room) -------------------------------------------------------------------
    @staticmethod
    def _iou(a, b):
        ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _thumb(frame, box):
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if crop.size == 0:
            return None
        return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (16, 16)).astype(np.int16)

    def _cache_get(self, frame, box, idx):
        """CLIP's last verdict for an animal that is in nearly the same place and looks the same."""
        now = time.time()
        self._clip_cache = [c for c in self._clip_cache if now - c["t"] < CLIP_CACHE_SECS]
        th = self._thumb(frame, box)
        if th is None:
            return None
        for c in self._clip_cache:
            if c["idx"] == idx and self._iou(c["box"], box) > 0.6 and float(np.abs(c["th"] - th).mean()) < 25:
                return c["ref"]
        return None

    def _cache_put(self, frame, box, idx, ref):
        th = self._thumb(frame, box)
        if th is not None:
            self._clip_cache.append({"t": time.time(), "idx": idx, "box": box, "th": th, "ref": ref})
            self._clip_cache = self._clip_cache[-12:]

    def _soft_confirm(self, name, box, accepted=False):
        """True when this intruder was already seen (same kind, same place) a moment ago."""
        now = time.time()
        self._seen_intruders = [s for s in self._seen_intruders if now - s["t"] < SOFT_WINDOW]
        seen = any(s["name"] == name and self._iou(s["box"], box) > 0.25 for s in self._seen_intruders)
        self._seen_intruders.append({"t": now, "name": name, "box": box})
        self._seen_intruders = self._seen_intruders[-12:]
        return seen

    def _refine_many(self, frame, boxes):
        """The second check for several animals in ONE pass through CLIP (faster than one pass per animal)."""
        out = [None] * len(boxes)
        if self.clip is None or not boxes:
            return out
        try:
            h, w = frame.shape[:2]
            tensors, slots = [], []
            for k, (x1, y1, x2, y2) in enumerate(boxes):
                px, py = int((x2 - x1) * 0.08), int((y2 - y1) * 0.08)
                x1, y1, x2, y2 = max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)
                if x2 - x1 < 20 or y2 - y1 < 20:
                    continue
                crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                tensors.append(self.clip_pre(Image.fromarray(crop)))
                slots.append(k)
            if not tensors:
                return out
            batch = self._torch.stack(tensors).to(self.device)
            with self._torch.no_grad():
                f = self.clip.encode_image(batch)
                f = f / f.norm(dim=-1, keepdim=True)
                probs = (100.0 * f @ self.text_feats.T).softmax(dim=-1)
            best_p, best_i = probs.max(dim=-1)
            for n, k in enumerate(slots):
                out[k] = (int(best_i[n]), float(best_p[n]))
        except Exception:
            return [self._refine(frame, b) for b in boxes]      # fall back to one-by-one
        return out

    def detect(self, frame, fast=False, busy=False):
        """fast=True is used by the live control room: smaller input, fewer second checks, fewer CPU threads."""
        with self._lock:
            try:
                import torch
                want = self._threads_fast if fast else self._threads_full
                if torch.get_num_threads() != want:
                    torch.set_num_threads(want)
            except Exception:
                pass
            return self._detect(frame, fast, busy)

    def _detect(self, frame, fast=False, busy=False):
        t_yolo = time.time()
        result = self.world.predict(frame, conf=CONF, iou=0.5, imgsz=(self._fast_size if int(busy) <= 1 else min(self._fast_size, 480 if int(busy) == 2 else 416 if int(busy) == 3 else 384)) if fast else 640,
                                    agnostic_nms=True, verbose=False)[0]
        self.t_yolo = time.time() - t_yolo
        t_clip = time.time()
        detections, annotated, rejected = [], frame.copy(), []
        self.last_rejected = rejected          # intruder guesses that were too unsure (shown by diagnose_video.py)
        if result.boxes is not None:
            limit = (4 if int(busy) <= 1 else 3) if fast else 8
            items = []
            for b in sorted(result.boxes, key=lambda x: -float(x.conf[0]))[:limit]:   # at most a few animals per frame
                items.append((int(b.cls[0]), float(b.conf[0]), [int(v) for v in b.xyxy[0].tolist()]))
            # Every animal gets the second check, even in fast mode: YOLO-World sometimes calls a leopard a
            # cat, dog or cow with high confidence, and only CLIP can correct that.
            refs, need = [None] * len(items), []
            for k, (idx, conf, box) in enumerate(items):
                if fast and CLASSES[idx] in SKIP_CLIP_ANIMALS and conf >= SKIP_CLIP_CONF:
                    refs[k] = (idx, 1.0)                  # clearly this animal: no second check needed (saves about half a second)
                    continue
                if fast and CLASSES[idx] in INTRUDERS and conf >= CLIP_SKIP_INTRUDER_CONF:
                    continue                              # clear wild animal: YOLO-World alone is quick and sure enough
                cached = self._cache_get(frame, box, idx) if (fast and self.clip is not None) else None
                if cached is not None:
                    refs[k] = cached                      # same animal, same place as a moment ago: no need to ask CLIP again
                else:
                    need.append(k)
            if need:
                for k, r in zip(need, self._refine_many(frame, [items[k][2] for k in need])):
                    refs[k] = r
                    if fast and r is not None:
                        self._cache_put(frame, items[k][2], items[k][0], r)
            for (idx, conf, box), ref in zip(items, refs):
                yolo_name, yolo_conf = CLASSES[idx], round(conf, 3)
                clip_name = clip_prob = None
                if ref is not None:
                    c_idx, c_prob = ref
                    clip_name, clip_prob = CLASSES[c_idx], round(c_prob, 3)
                    needed = CLIP_MIN_INTRUDER if (CLASSES[idx] in LIVESTOCK and CLASSES[c_idx] in INTRUDERS) else CLIP_MIN
                    if c_idx != idx and c_prob >= needed:        # CLIP disagrees and is sure enough
                        idx, conf = c_idx, round((conf + c_prob) / 2, 3)
                    elif c_idx == idx:                           # both models agree: that makes us more sure, so a far-away
                        conf = round(max(conf, (conf + c_prob) / 2), 3)   # or half-hidden animal is recognised earlier
                name = CLASSES[idx]
                if name == "person" and conf < PERSON_MIN_CONF:
                    rejected.append((name, round(conf, 3)))
                    continue
                need_conf = MIN_CONF.get(name, INTRUDER_MIN_CONF)
                if name in INTRUDERS and conf < need_conf:
                    # live Control room: a wild animal that is fairly sure (40%+) and was ALSO seen a moment ago in the
                    # same place is accepted straight away, instead of waiting for one very confident picture
                    if not (fast and conf >= min(INTRUDER_SOFT_CONF, need_conf) and self._soft_confirm(name, box)):
                        rejected.append((name, round(conf, 3)))
                        continue                  # not sure enough to raise an alarm
                elif name in INTRUDERS and fast:
                    self._soft_confirm(name, box)             # remember it, so a slightly lower next picture does not flicker
                detections.append({"animal": name, "confidence": round(conf, 3), "box": box,
                                   "yolo": yolo_name, "yolo_conf": yolo_conf, "clip": clip_name, "clip_prob": clip_prob})
            detections = self._drop_nested(detections)    # no weak "ghost" box inside a bigger animal's box
            for d in detections:
                self._draw(annotated, d["animal"], d["confidence"], tuple(d["box"]))
        self.t_clip = time.time() - t_clip
        if rejected and not fast:                       # upload page: say in the terminal what was too unsure, so it can be tuned
            print("[detect] too unsure to count: " + ", ".join(f"{n} {c*100:.0f}%" for n, c in rejected), flush=True)
        return detections, annotated

    @staticmethod
    def _drop_nested(dets):
        """YOLO-World sometimes finds a second, weak 'animal' INSIDE a big animal (its legs or belly called a sheep).
        A box that lies mostly inside a bigger, surer box, is much smaller than it and is itself not sure (under 45%)
        is a ghost of the same animal, so it is removed. A real small animal (45% or more) is kept."""
        def area(b): return max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        keep = []
        for d in dets:
            a, drop = area(d["box"]), False
            for o in dets:
                if o is d or o["confidence"] <= d["confidence"] or d["confidence"] >= 0.45:
                    continue
                b1, b2 = d["box"], o["box"]
                ix = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0])) * max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
                if a > 0 and ix / a >= 0.7 and a <= 0.5 * area(b2):
                    drop = True
                    break
            if not drop:
                keep.append(d)
        return keep

    @staticmethod
    def _draw(img, name, conf, box):
        x1, y1, x2, y2 = box
        label = f"{name} {conf*100:.0f}%"
        if name == "person":
            color, text, label = PURPLE, None, f"HUMAN {conf*100:.0f}%"    # a human: purple, no intrusion text
        elif name in LIVESTOCK:
            color, text = GREEN, None             # livestock: green, no intrusion text
        else:
            color, text = RED, "INTRUSION DETECTED"
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        font, pad = cv2.FONT_HERSHEY_SIMPLEX, 6
        (lw, lh), _ = cv2.getTextSize(label, font, 0.55, 2)
        (hw, hh), _ = cv2.getTextSize(text or "", font, 0.65, 2)
        head_h = (hh + 2 * pad) if text else 0
        lab_h = lh + 2 * pad
        width = max(lw, hw if text else 0) + 8
        top = y1 - head_h - lab_h
        if top < 0:                                    # no room above the box (it touches the top of the picture):
            top = y1 + 2                               # put the labels inside the box, below its top edge
        left = max(0, min(x1, img.shape[1] - width - 2))
        if text:                                       # heading, then the name and percentage under it - never on top of each other
            cv2.rectangle(img, (left, top), (left + width, top + head_h), color, -1)
            cv2.putText(img, text, (left + 4, top + head_h - pad), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.rectangle(img, (left, top + head_h), (left + width, top + head_h + lab_h), color, -1)
        cv2.putText(img, label, (left + 4, top + head_h + lab_h - pad), font, 0.55, (255, 255, 255), 2, cv2.LINE_AA)