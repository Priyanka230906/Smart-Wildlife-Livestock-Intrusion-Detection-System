r"""OPTIONAL, for later: train your own detector on photos of the animals on YOUR farm.

You do NOT need this to add animals: the easier way is custom_animals.json (see custom_animals.example.json).
Training is worth it only when the ready-made detector keeps getting one animal wrong.

What you need
  1. 100 to 200 photos of EACH animal (different days, light, distances, and also without animals).
  2. Draw a box around every animal in every photo and name it, using a free tool such as Roboflow or LabelImg.
  3. Export the labelled photos in "YOLOv8" format. You get a folder with data.yaml, train/, valid/ (and test/).

Then, in the project folder:
    python train_custom_model.py "C:\path\to\export\data.yaml"            (about 50 rounds; it takes hours on a laptop)
    python train_custom_model.py --try "C:\path\to\a photo or folder.jpg"  (see what the new model finds)

The best model is saved as models\custom_best.pt. The program does not use it automatically yet:
test it first with --try, and compare it with the ready-made detector on the same photos.
This script has not been run by the author on real farm photos.
"""
import sys
from pathlib import Path


def train(data_yaml, epochs=50, imgsz=640):
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")                       # the smallest model: the only one a laptop can train in reasonable time
    model.train(data=data_yaml, epochs=epochs, imgsz=imgsz, device="cpu", workers=2, patience=15,
                project="runs_custom", name="farm", exist_ok=True)
    best = getattr(getattr(model, "trainer", None), "best", None) or Path("runs_custom/farm/weights/best.pt")
    out = Path("models"); out.mkdir(exist_ok=True)
    target = out / "custom_best.pt"
    target.write_bytes(Path(best).read_bytes())
    print(f"\nDone. The trained model is saved as {target}")
    print("Next: python train_custom_model.py --try \"a photo or folder\"")


def try_model(path):
    from ultralytics import YOLO
    weights = Path("models/custom_best.pt")
    if not weights.exists():
        raise SystemExit("models/custom_best.pt does not exist yet. Train first.")
    model = YOLO(str(weights))
    p = Path(path)
    files = sorted(f for f in (p.glob("*") if p.is_dir() else [p]) if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"))
    for f in files:
        res = model.predict(str(f), conf=0.25, verbose=False)[0]
        seen = ", ".join(f"{model.names[int(b.cls[0])]} {float(b.conf[0]) * 100:.0f}%" for b in res.boxes) or "nothing"
        print(f"{f.name}: {seen}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--try":
        try_model(sys.argv[2])
    elif len(sys.argv) >= 2 and not sys.argv[1].startswith("--"):
        train(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 50)
    else:
        raise SystemExit(__doc__)