"""Draw the dataset charts from the raw XML labels and the finished split.

Usage:
    python data_prep/eda.py --raw path/to/India --out reports/dataset
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from prepare_dataset import CLASSES, NAMES, SPLITS, Photo, read_xml

BLUE, GREY = "#2f6db3", "#b8bec6"
LABELS = [f"{c}\n{n.replace('_', ' ')}" for c, n in zip(CLASSES, NAMES)]


def bar(ax: plt.Axes, labels: list[str], values: list[int], title: str, ylabel: str, color=BLUE) -> None:
    bars = ax.bar(labels, values, color=color, width=0.65)
    ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=3)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.12)


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def class_counts(photos: list[Photo], out: Path) -> None:
    boxes = Counter(b[0] for p in photos for b in p.boxes)
    images = Counter(c for p in photos for c in {b[0] for b in p.boxes})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    bar(axes[0], LABELS, [boxes[c] for c in CLASSES], "Damage boxes per class", "boxes")
    bar(axes[1], LABELS, [images[c] for c in CLASSES], "Photos containing each class", "photos")
    save(fig, out / "class_counts.png")


def photo_types(photos: list[Photo], out: Path) -> None:
    damaged = sum(bool(p.boxes) for p in photos)
    only_other = sum(not p.boxes and p.other_codes > 0 for p in photos)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    labels = ["has project\ndamage codes", "no damage\nlabelled", "only dropped\ncodes (left out)"]
    values = [damaged, len(photos) - damaged - only_other, only_other]
    bar(ax, labels, values, f"What the {len(photos):,} labelled photos contain", "photos", [BLUE, GREY, GREY])
    save(fig, out / "photo_types.png")


def box_sizes(photos: list[Photo], out: Path) -> None:
    share = {c: [] for c in CLASSES}
    for p in photos:
        for code, x1, y1, x2, y2 in p.boxes:
            share[code].append(100 * (x2 - x1) * (y2 - y1) / (p.width * p.height))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.boxplot([share[c] for c in CLASSES], tick_labels=LABELS, showfliers=False, patch_artist=True,
               boxprops={"facecolor": "#cfe0f3", "edgecolor": BLUE}, medianprops={"color": "black"})
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01%", "0.1%", "1%", "10%", "100%"])
    ax.set_ylabel("share of photo area (log scale)")
    ax.set_title("Box size per class (outliers hidden)", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, out / "box_sizes.png")
    for c in CLASSES:
        values = sorted(share[c])
        print(f"  {c}: median box covers {values[len(values) // 2]:.2f}% of the photo")


def boxes_per_photo(photos: list[Photo], out: Path) -> None:
    counts = Counter(min(len(p.boxes), 8) for p in photos if p.boxes)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bar(ax, [str(n) if n < 8 else "8+" for n in range(1, 9)], [counts[n] for n in range(1, 9)],
        "Damage boxes per damaged photo", "photos")
    ax.set_xlabel("boxes in the photo")
    save(fig, out / "boxes_per_photo.png")


def split_balance(photos: list[Photo], split_csv: Path, out: Path) -> None:
    with split_csv.open(newline="") as f:
        split_of = {r["image"]: r["split"] for r in csv.DictReader(f)}
    boxes = {s: Counter(b[0] for p in photos if split_of.get(p.stem) == s for b in p.boxes) for s in SPLITS}
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(13, 4.2))
    for ax, code, name in zip(axes, CLASSES, NAMES):
        bar(ax, list(SPLITS), [boxes[s][code] for s in SPLITS], f"{code} {name.replace('_', ' ')}", "boxes")
    save(fig, out / "split_balance.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True, help="extracted India folder")
    parser.add_argument("--split-csv", type=Path, default=Path(__file__).with_name("split.csv"))
    parser.add_argument("--out", type=Path, default=Path("reports/dataset"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    photos = [read_xml(f) for f in sorted((args.raw / "train" / "annotations" / "xmls").glob("*.xml"))]
    class_counts(photos, args.out)
    photo_types(photos, args.out)
    box_sizes(photos, args.out)
    boxes_per_photo(photos, args.out)
    split_balance(photos, args.split_csv, args.out)


if __name__ == "__main__":
    main()
