"""Shrinks big demo videos so the Control room can play them smoothly on a laptop.

Run once, in the project folder:   python shrink_videos.py

Every video in demo_videos that is wider than 700 pixels (or faster than 20 frames per second) is
re-saved at 640 pixels wide and 15 frames per second. The originals are NOT deleted: they are moved to
the folder demo_videos_original, so you can always put them back.
"""
import os, shutil, sys, time
import cv2

SRC = "demo_videos"
BACKUP = "demo_videos_original"
EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm")
OUT_W, OUT_FPS = 640, 15


def shrink_all(log=print, SRC=SRC, BACKUP=BACKUP):
    """Shrink every big video in SRC (originals go to BACKUP). Returns how many were shrunk."""
    def print(*parts, **ignored):                       # every message goes to log()
        log(" ".join(str(p) for p in parts))
    if not os.path.isdir(SRC):
        print("Folder demo_videos not found. Run this in the project folder.")
        return 0
    os.makedirs(BACKUP, exist_ok=True)
    done = 0
    for name in sorted(os.listdir(SRC)):
        path = os.path.join(SRC, name)
        if not name.lower().endswith(EXT) or not os.path.isfile(path):
            continue
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print("Skipping (cannot open):", name)
            continue
        w, h = int(cap.get(3)), int(cap.get(4))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if w <= 700 and fps <= 20:
            print(f"Already small, left as it is: {name}  ({w}x{h}, {fps:.0f} fps)")
            cap.release()
            continue
        out_h = int(h * OUT_W / w) // 2 * 2
        tmp = os.path.join(SRC, "_tmp_" + os.path.splitext(name)[0] + ".mp4")
        writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), OUT_FPS, (OUT_W, out_h))
        print(f"Shrinking {name}  ({w}x{h}, {fps:.0f} fps, {total} frames) ...", flush=True)
        t0, acc, n_in, n_out = time.time(), 0.0, 0, 0
        while True:
            ok = cap.grab()                      # decode every frame once
            if not ok:
                break
            n_in += 1
            acc += OUT_FPS / fps                 # keep about OUT_FPS frames per second
            if acc >= 1.0:
                acc -= 1.0
                ok, frame = cap.retrieve()
                if ok:
                    writer.write(cv2.resize(frame, (OUT_W, out_h)))
                    n_out += 1
            if n_in % 300 == 0:
                print(f"   ... {n_in} / {total or '?'} frames", flush=True)
        cap.release()
        writer.release()
        shutil.move(path, os.path.join(BACKUP, name))            # keep the original safe
        final = os.path.join(SRC, os.path.splitext(name)[0] + ".mp4")
        os.replace(tmp, final)
        print(f"   done in {time.time() - t0:.0f} s -> {os.path.basename(final)} ({OUT_W}x{out_h}, {OUT_FPS} fps)")
        done += 1
    if done:
        print(f"Finished. {done} video(s) shrunk. Originals are in '{BACKUP}'.")
    return done


def main():
    done = shrink_all()
    if not done:
        print("Nothing to shrink.")


if __name__ == "__main__":
    main()