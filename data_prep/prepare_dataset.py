"""Turn the raw RDD2022 India data into a YOLO dataset.

Steps: read the XML labels, keep the four project damage codes, keep some
no-damage photos, split by scene group, then write images, labels and data.yaml.

Usage:
    python data_prep/prepare_dataset.py --raw path/to/India --out path/to/rdd_india_yolo
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

CLASSES = ["D00", "D10", "D20", "D40"]  # list position = YOLO class id. Do not reorder.
NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}

Box = tuple[str, float, float, float, float]  # code, xmin, ymin, xmax, ymax


@dataclass(frozen=True)
class Photo:
    stem: str
    width: int
    height: int
    boxes: tuple[Box, ...]  # project damage codes only
    other_codes: int  # number of boxes with a dropped code


def read_xml(path: Path) -> Photo:
    root = ET.parse(path).getroot()
    boxes, dropped = [], 0
    for obj in root.iter("object"):
        code = obj.findtext("name", "").strip()
        if code not in CLASSES:
            dropped += 1
            continue
        b = obj.find("bndbox")
        boxes.append((code, *(float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))))
    size = root.find("size")
    return Photo(path.stem, int(size.findtext("width")), int(size.findtext("height")), tuple(boxes), dropped)


def to_yolo(box: Box, width: int, height: int) -> str:
    """Corner pixels -> 'class x_center y_center width height', each scaled to 0-1."""
    code, x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid box {box} for a {width}x{height} image")
    values = ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height)
    return f"{CLASSES.index(code)} " + " ".join(f"{v:.6f}" for v in values)


def select_photos(photos: list[Photo], background_share: float, seed: int) -> list[Photo]:
    """Keep all damaged photos plus a random sample of clean ones.

    Photos whose only labels are dropped codes are left out: they do show
    something on the road, so calling them "no damage" would be wrong.
    """
    damaged = [p for p in photos if p.boxes]
    clean = [p for p in photos if not p.boxes and p.other_codes == 0]
    wanted = round(len(damaged) * background_share / (1 - background_share))
    sample = random.Random(seed).sample(clean, min(wanted, len(clean)))
    return sorted(damaged + sample, key=lambda p: p.stem)


def split_by_group(photos: list[Photo], group_of: dict[str, int], seed: int, tries: int = 300) -> dict[str, str]:
    """Assign whole scene groups to splits. Returns {photo stem: split}.

    Every group goes to one split. Each try shuffles the groups, places the
    biggest first, and sends each to the split that needs its contents most.
    The try whose class balance is closest to 70/15/15 wins.
    """
    groups: dict[int, Counter] = defaultdict(Counter)
    for p in photos:
        counts = groups[group_of[p.stem]]
        counts["photos"] += 1
        counts["clean"] += not p.boxes
        for code in {b[0] for b in p.boxes}:
            counts[code] += 1
    totals = sum(groups.values(), Counter())

    def cost(filled: dict[str, Counter]) -> float:
        return sum((filled[s][k] / totals[k] - share) ** 2 / share for s, share in SPLITS.items() for k in totals)

    rng = random.Random(seed)
    best_cost, best = float("inf"), {}
    for _ in range(tries):
        order = sorted(groups, key=lambda g: (-groups[g]["photos"] * rng.uniform(0.5, 1.5), g))
        filled = {s: Counter() for s in SPLITS}
        chosen = {}
        for g in order:
            need = {
                s: sum(n / totals[k] * (share - filled[s][k] / totals[k]) / share for k, n in groups[g].items() if n)
                for s, share in SPLITS.items()
            }
            split = max(need, key=need.get)
            chosen[g] = split
            filled[split].update(groups[g])
        if (c := cost(filled)) < best_cost:
            best_cost, best = c, chosen
    return {p.stem: best[group_of[p.stem]] for p in photos}


def write_dataset(photos: list[Photo], split_of: dict[str, str], images: Path, out: Path) -> None:
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
    for p in photos:
        split = split_of[p.stem]
        shutil.copy2(images / f"{p.stem}.jpg", out / "images" / split)
        lines = [to_yolo(b, p.width, p.height) for b in p.boxes]
        # An empty label file tells YOLO "this photo has no damage".
        (out / "labels" / split / f"{p.stem}.txt").write_text("".join(f"{line}\n" for line in lines))
    names = "".join(f"  {i}: {n}  # {c}\n" for i, (n, c) in enumerate(zip(NAMES, CLASSES)))
    (out / "data.yaml").write_text(
        "# No 'path' key on purpose: YOLO then looks in the folder that holds this file.\n"
        f"train: images/train\nval: images/val\ntest: images/test\n\nnames:\n{names}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True, help="extracted India folder")
    parser.add_argument("--out", type=Path, required=True, help="new folder for the YOLO dataset")
    parser.add_argument("--groups", type=Path, default=Path(__file__).with_name("scene_groups.csv"))
    parser.add_argument("--split-csv", type=Path, default=Path(__file__).with_name("split.csv"))
    parser.add_argument("--background", type=float, default=0.10, help="share of no-damage photos (0 to <1)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists. Delete it or choose another folder.")

    photos = [read_xml(f) for f in sorted((args.raw / "train" / "annotations" / "xmls").glob("*.xml"))]
    if not photos:
        raise SystemExit(f"No XML files found under {args.raw}")
    with args.groups.open(newline="") as f:
        group_of = {row["image"]: int(row["group"]) for row in csv.DictReader(f)}

    kept = select_photos(photos, args.background, args.seed)
    split_of = split_by_group(kept, group_of, args.seed)
    write_dataset(kept, split_of, args.raw / "train" / "images", args.out)
    with args.split_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "group", "split"])
        writer.writerows((p.stem, group_of[p.stem], split_of[p.stem]) for p in kept)

    print(f"raw photos {len(photos)} -> kept {len(kept)}")
    print(f"{'split':<7}{'photos':>8}{'clean':>7}" + "".join(f"{c:>7}" for c in CLASSES) + "   (boxes per class)")
    for split in SPLITS:
        part = [p for p in kept if split_of[p.stem] == split]
        boxes = Counter(b[0] for p in part for b in p.boxes)
        clean = sum(not p.boxes for p in part)
        print(f"{split:<7}{len(part):>8}{clean:>7}" + "".join(f"{boxes[c]:>7}" for c in CLASSES))


if __name__ == "__main__":
    main()
