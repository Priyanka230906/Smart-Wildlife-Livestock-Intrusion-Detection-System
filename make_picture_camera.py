"""Turns your animal pictures into one 'camera' video for the Control room.

1. Put your pictures (jpg, png, webp, bmp) in the folder  animal_pictures  next to this file.
2. Run:   python make_picture_camera.py
3. It makes  picture_camera\\picture_camera.mp4  and prints the path.
4. Open the Cameras page, add a camera and paste that path as the Stream URL.
   The Control room then shows each picture for a few seconds, again and again, like a farm camera.
"""
import sys
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PICTURES = HERE / "animal_pictures"
OUT_DIR = HERE / "picture_camera"
SECONDS_PER_PICTURE = 8          # how long each picture stays on screen
FPS = 10
W, H = 854, 480
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def fit(img):
    """Resize without stretching, centred on a dark background."""
    h, w = img.shape[:2]
    scale = min(W / w, H / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((H, W, 3), 18, np.uint8)
    x, y = (W - nw) // 2, (H - nh) // 2
    canvas[y:y + nh, x:x + nw] = small
    return canvas

def main():
    if not PICTURES.exists():
        PICTURES.mkdir()
        print(f"I made the folder {PICTURES}. Put your animal pictures in it and run this again.")
        return 1
    files = sorted(p for p in PICTURES.iterdir() if p.suffix.lower() in EXT)
    if not files:
        print(f"There are no pictures in {PICTURES}. Put .jpg or .png pictures there and run this again.")
        return 1
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "picture_camera.mp4"
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    used = 0
    for p in files:
        data = np.fromfile(str(p), dtype=np.uint8)          # works with spaces and non-English letters in the name
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            print("  skipped (cannot read):", p.name)
            continue
        frame = fit(img)
        for _ in range(SECONDS_PER_PICTURE * FPS):
            vw.write(frame)
        used += 1
        print("  added:", p.name)
    vw.release()
    if used == 0:
        print("No picture could be read.")
        return 1
    print(f"\nDone: {used} pictures, {used * SECONDS_PER_PICTURE} seconds in a loop.")
    print("Paste this as the Stream URL on the Cameras page:\n")
    print("   " + str(out))
    return 0

if __name__ == "__main__":
    sys.exit(main())