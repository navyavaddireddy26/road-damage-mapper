# Temporary rule: replace with Divya's scoring when it is ready.
TYPE_POINTS = {"Longitudinal crack": 1, "Transverse crack": 1,
               "Alligator crack": 2, "Pothole": 3}
ACTIONS = {"High": "Repair first", "Medium": "Repair soon", "Low": "Monitor"}


def rate(detections, width, height):
    if not detections:
        return None

    damaged = sum((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
                  for d in detections)
    share = damaged / (width * height)

    score = max(TYPE_POINTS[d["label"]] for d in detections)
    score += 2 if share > 0.05 else 1 if share > 0.01 else 0
    score += 1 if len(detections) >= 3 else 0

    return "High" if score >= 5 else "Medium" if score >= 3 else "Low"

    