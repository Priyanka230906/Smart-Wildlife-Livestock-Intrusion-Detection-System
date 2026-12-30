"""Builds a realistic "farm camera" video from several short animal clips.

It joins the clips in alphabetical order, fits them to one size, and adds a CCTV-style overlay
(camera name, running date/time, blinking REC dot), so the result looks like a real farm camera.

It also accepts PICTURES (jpg/png): each picture becomes a few seconds of "live" footage with a slow
camera zoom and a little sensor noise. If raw_clips is empty it uses the pictures in test_images.

Usage (run in the project folder):
    python make_farm_video.py                         -> reads raw_clips/ (or test_images/), writes demo_videos/farm_camera_1.mp4
    python make_farm_video.py raw_clips farm_camera_2 "FARM CAMERA 2 - NORTH FIELD"

Name your clips so they play in the order you want, for example:
    1_cows.mp4  2_goats.mp4  3_tiger.mp4  4_sheep.mp4  5_leopard.mp4  6_horse.mp4  7_elephant.mp4
"""
import glob, os, sys
import numpy as np
from datetime import datetime, timedelta
import cv2

W, H, FPS = 960, 540, 15
SECONDS_PER_CLIP = 12            # each video clip is cut to at most this many seconds
SECONDS_PER_IMAGE = 9            # each picture stays this many seconds (with a slow zoom), then the next one follows
NOISE_POOL = 6                   # a few ready-made noise frames, reused for speed
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
EXT = VIDEO_EXT + IMAGE_EXT


def fit_cover(frame, tw=W, th=H):
    """Scale to fill tw x th and centre-crop (no black bars)."""
    h, w = frame.shape[:2]
    scale = max(tw / w, th / h)
    frame = cv2.resize(frame, (int(w * scale) + 1, int(h * scale) + 1))
    h, w = frame.shape[:2]
    x, y = (w - tw) // 2, (h - th) // 2
    return frame[y:y + th, x:x + tw]


_noise = []


def make_noise():
    """A few small, ready-made noise frames (fast saturating add/subtract is much quicker than random each frame)."""
    rng = np.random.default_rng(7)
    for _ in range(NOISE_POOL):
        n = rng.normal(0, 3.5, (H, W, 3))
        _noise.append((np.clip(n, 0, 255).astype(np.uint8), np.clip(-n, 0, 255).astype(np.uint8)))


def picture_frame(base, p, n):
    """One frame of a slow zoom-in over a picture (p = progress 0..1), with a little noise."""
    bh, bw = base.shape[:2]
    cw = int(bw - (bw - W) * p)
    ch = int(bh - (bh - H) * p)
    drift = int(6 * np.sin(n / 40.0))
    x = max(0, min(bw - cw, (bw - cw) // 2 + drift))
    y = max(0, min(bh - ch, (bh - ch) // 2))
    out = cv2.resize(base[y:y + ch, x:x + cw], (W, H), interpolation=cv2.INTER_LINEAR)
    plus, minus = _noise[n % len(_noise)]
    return cv2.subtract(cv2.add(out, plus), minus)


def overlay(frame, label, clock, n):
    cv2.putText(frame, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    stamp = clock.strftime("%d-%m-%Y  %H:%M:%S")
    cv2.putText(frame, stamp, (W - 330, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, stamp, (W - 330, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    if (n // (FPS // 2)) % 2 == 0:                       # blinking red REC dot
        cv2.circle(frame, (W - 90, 30), 8, (0, 0, 255), -1)
    cv2.putText(frame, "REC", (W - 74, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "raw_clips"
    name = sys.argv[2] if len(sys.argv) > 2 else "farm_camera_1"
    label = sys.argv[3] if len(sys.argv) > 3 else "FARM CAMERA 1 - NORTH FIELD"
    def find(folder):
        return sorted((p for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith(EXT)), key=str.lower)
    clips = find(src)
    if not clips and len(sys.argv) <= 1:                 # default folder is empty: use the test pictures
        print("raw_clips is empty - using the pictures in test_images instead.")
        clips = find("test_images")
    if not clips:
        print(f"No videos or pictures found in '{src}'. Put your animal clips or pictures there first.")
        return
    os.makedirs("demo_videos", exist_ok=True)
    make_noise()
    out_path = os.path.join("demo_videos", name + ".mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    clock = datetime.now().replace(microsecond=0) - timedelta(minutes=3)
    n = 0
    for path in clips:
        if path.lower().endswith(IMAGE_EXT):             # a picture: turn it into live-looking footage
            img = cv2.imread(path)
            if img is None:
                print("Skipping (cannot open):", path)
                continue
            print(f"Adding {os.path.basename(path)} ...", flush=True)
            base = fit_cover(img, int(W * 1.2), int(H * 1.2))
            total_out = SECONDS_PER_IMAGE * FPS
            for k in range(total_out):
                frame = picture_frame(base, k / max(1, total_out - 1), n)
                writer.write(overlay(frame, label, clock + timedelta(seconds=n // FPS), n))
                n += 1
            print(f"Added {os.path.basename(path)}  ({SECONDS_PER_IMAGE:.1f} s, picture)")
            continue
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print("Skipping (cannot open):", path)
            continue
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_out = int(min(SECONDS_PER_CLIP, (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1e9) / src_fps) * FPS)
        acc, frame, written = 0.0, None, 0
        while written < total_out:
            while acc <= 0:                              # advance source frames to match the output rate
                ok, nxt = cap.read()
                if not ok:
                    break
                frame, acc = nxt, acc + 1
            if frame is None or acc <= 0:
                break
            acc -= src_fps / FPS
            out = overlay(fit_cover(frame).copy(), label, clock + timedelta(seconds=n // FPS), n)
            writer.write(out)
            n += 1
            written += 1
        cap.release()
        print(f"Added {os.path.basename(path)}  ({written / FPS:.1f} s)")
    writer.release()
    print(f"\nDone: {out_path}  (total {n / FPS:.0f} s)")
    print("Restart the app, open Control room, and press Start all cameras.")


if __name__ == "__main__":
    main()