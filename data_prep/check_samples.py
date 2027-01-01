"""Draw the converted YOLO boxes on random photos so a person can check them.

Boxes are read back from the finished .txt files, not from the XML, so a
conversion mistake would be visible here.

Usage:
    python data_prep/check_samples.py --data path/to/rdd_india_yolo --out path/to/check
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from prepare_dataset import CLASSES

COLORS = [(0, 165, 255), (255, 0, 255), (0, 255, 255), (0, 0, 255)]  # BGR, one per class
COLUMNS, ROWS, TILE = 5, 2, 420


def draw(image_path: Path, label_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    height, width = image.shape[:2]
    for line in label_path.read_text().splitlines():
        cls, xc, yc, w, h = line.split()
        xc, w = float(xc) * width, float(w) * width
        yc, h = float(yc) * height, float(h) * height
        x1, y1 = round(xc - w / 2), round(yc - h / 2)
        color = COLORS[int(cls)]
        cv2.rectangle(image, (x1, y1), (round(xc + w / 2), round(yc + h / 2)), color, 4)
        cv2.putText(image, CLASSES[int(cls)], (x1, max(y1 - 8, 24)), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    cv2.putText(image, image_path.stem, (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
    return cv2.resize(image, (TILE, TILE), interpolation=cv2.INTER_AREA)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="finished YOLO dataset folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    labels = [f for f in sorted((args.data / "labels").rglob("*.txt")) if f.stat().st_size > 0]
    sample = random.Random(args.seed).sample(labels, min(args.count, len(labels)))
    tiles = [draw(args.data / "images" / f.parent.name / f"{f.stem}.jpg", f) for f in sample]

    per_sheet = COLUMNS * ROWS
    for n, start in enumerate(range(0, len(tiles), per_sheet), 1):
        page = tiles[start : start + per_sheet]
        page += [np.full((TILE, TILE, 3), 255, np.uint8)] * (per_sheet - len(page))
        rows = [np.hstack(page[r * COLUMNS : (r + 1) * COLUMNS]) for r in range(ROWS)]
        cv2.imwrite(str(args.out / f"check_{n}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(tiles)} photos drawn in {args.out}")


if __name__ == "__main__":
    main()
