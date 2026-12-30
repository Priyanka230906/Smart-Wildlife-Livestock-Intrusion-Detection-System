# Anything that is not livestock counts as an intruder. Keep these lists in sync with
# animal_detection.py (it is the single source of truth).
from animal_detection import LIVESTOCK, INTRUDERS

WILDLIFE = set(INTRUDERS)
LIVESTOCK = set(LIVESTOCK)

def classify_intrusions(detections, threshold=0.30):
    found = []
    for detection in detections:
        animal = str(detection.get("animal", "")).strip().lower()
        confidence = float(detection.get("confidence", 0))
        if animal in WILDLIFE and confidence >= threshold:
            found.append(detection)
    return found