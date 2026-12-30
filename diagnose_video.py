r"""Shows, second by second, what the detector sees in a video and how long each detection takes.

    python diagnose_video.py "demo_videos\elephant video.mp4"
    python diagnose_video.py "demo_videos\cow video.mp4" 90        (look at the first 90 seconds)

It tells you:  1) whether the video file is too big for this computer to play smoothly,
               2) how long one detection takes here,
               3) at which second each animal is first recognised, and which guesses were too unsure.
Send the printed text to your helper if something looks wrong. Nothing in the project is changed.
"""
import os, sys, time
import cv2


def run(path, seconds=60, detector=None, log=print):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        log("Cannot open this video:", path)
        return
    w, h = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    length = total / fps if total else seconds
    log(f"Video: {os.path.basename(path)}   {w}x{h}, {fps:.0f} pictures per second, about {length:.0f} seconds long")

    t0, n = time.time(), 0                                   # 1) how fast can this computer read the file?
    while n < 120 and cap.grab():
        n += 1
    speed = n / max(1e-6, time.time() - t0)
    verdict = "OK" if speed > fps * 1.5 else "TOO SLOW for this computer: run  python shrink_videos.py  (it shrinks the video once)"
    log(f"Reading speed here: {speed:.0f} pictures per second (the video needs {fps:.0f}) -> {verdict}")

    if detector is None:
        from animal_detection import AnimalDetector
        log("Loading the models (this takes a while)...")
        t0 = time.time()
        detector = AnimalDetector()
        log(f"Models loaded in {time.time() - t0:.0f} s. Warming them up...")
        detector.warm_up([path], log=log)
    log("")
    log(" second | what the detector sees                          | time   | too unsure to count")
    log("--------+--------------------------------------------------+--------+--------------------")
    first_seen, times = {}, []
    for sec in range(int(min(seconds, length))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
        ok, frame = cap.read()
        if not ok:
            break
        fh, fw = frame.shape[:2]
        if fw != 640:
            frame = cv2.resize(frame, (640, int(fh * 640 / fw)))
        t0 = time.time()
        dets, _ = detector.detect(frame, fast=True)
        took = time.time() - t0
        times.append(took)
        seen = ", ".join(f"{d['animal']} {round(d['confidence'] * 100)}%" for d in dets) or "nothing"
        for d in dets:
            first_seen.setdefault(d["animal"], sec)
        unsure = ", ".join(f"{a} {round(c * 100)}%" for a, c in getattr(detector, "last_rejected", []))
        log(f" {sec:5d}s | {seen[:48]:48s} | {took:4.1f} s | {unsure}")
    if times:
        log("")
        log(f"One detection takes {sum(times) / len(times):.1f} s on average (slowest {max(times):.1f} s).")
        for a, s in first_seen.items():
            log(f"  {a}: first recognised at second {s}")
        if sum(times) / len(times) > 2.5:
            log("A detection takes more than 2.5 s, so animals that pass quickly can be missed. Close other programs and plug in the charger.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python diagnose_video.py "demo_videos\\your video.mp4" [seconds]')
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60)