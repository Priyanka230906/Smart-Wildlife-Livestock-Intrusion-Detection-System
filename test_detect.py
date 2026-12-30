# Run:  python test_detect.py path/to/images_folder
# Writes annotated copies to ./test_output and prints what was found in each image.
import sys, cv2
from pathlib import Path
from animal_detection import AnimalDetector

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("test_images")
out = Path("test_output"); out.mkdir(exist_ok=True)
det = AnimalDetector()
for p in sorted(src.glob("*")):
    img = cv2.imread(str(p))
    if img is None:
        continue
    dets, annotated = det.detect(img)
    cv2.imwrite(str(out / p.name), annotated)
    print(p.name, "->", [(d["animal"], d["confidence"]) for d in dets] or "nothing detected")
