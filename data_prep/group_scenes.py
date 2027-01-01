"""Group photos that show the same stretch of road.

RDD2022 India file numbers are shuffled, so neighbouring numbers do not mean
neighbouring photos. Frames taken seconds apart can be thousands of numbers
apart. This script finds them by image content so the split can keep them together.

1. Shortlist the most similar photos using small grayscale thumbnails.
2. Confirm each candidate pair with SIFT keypoints and a RANSAC homography.
3. Join confirmed pairs into groups (if A~B and B~C, all three share a group).

Usage:
    python data_prep/group_scenes.py --raw path/to/India --out data_prep/scene_groups.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SIZE = 360  # working resolution for keypoints
ROAD_LIMIT = 0.8  # ignore the bottom 20%: the same car bonnet is in many photos


def load_features(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return (thumbnail vector, keypoint coordinates, descriptors)."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Cannot read image: {path}")
    thumb = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    thumb -= thumb.mean()
    thumb /= np.linalg.norm(thumb) + 1e-6

    gray = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    mask = np.zeros_like(gray)
    mask[: int(SIZE * ROAD_LIMIT)] = 255
    keypoints, descriptors = cv2.SIFT_create(nfeatures=500).detectAndCompute(gray, mask)
    points = np.array([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2)
    return thumb, points, descriptors


def count_inliers(a: tuple, b: tuple) -> int:
    """Count keypoint matches between two photos that agree on one geometry."""
    (_, pts_a, desc_a), (_, pts_b, desc_b) = a, b
    if desc_a is None or desc_b is None or len(desc_a) < 8 or len(desc_b) < 8:
        return 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return 0
    src = pts_a[[m.queryIdx for m in good]]
    dst = pts_b[[m.trainIdx for m in good]]
    _, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return 0 if inliers is None else int(inliers.sum())


def candidate_pairs(thumbs: np.ndarray, k: int) -> list[tuple[int, int]]:
    """Pair every photo with its k most similar thumbnails."""
    similarity = thumbs @ thumbs.T
    np.fill_diagonal(similarity, -1)
    nearest = np.argpartition(-similarity, k, axis=1)[:, :k]
    return sorted({(min(i, int(j)), max(i, int(j))) for i, row in enumerate(nearest) for j in row})


def connected_groups(n: int, edges: list[tuple[int, int]]) -> list[int]:
    """Union-find. Returns a group id per photo, numbered by first appearance."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[find(a)] = find(b)
    ids: dict[int, int] = {}
    return [ids.setdefault(find(i), len(ids)) for i in range(n)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True, help="extracted India folder")
    parser.add_argument("--out", type=Path, default=Path("data_prep/scene_groups.csv"))
    parser.add_argument("--neighbours", type=int, default=25, help="candidates per photo")
    parser.add_argument("--min-inliers", type=int, default=12, help="matches needed to call it the same scene")
    parser.add_argument("--pairs-out", type=Path, help="optional: save every candidate pair with its match count")
    args = parser.parse_args()

    images = sorted((args.raw / "train" / "images").glob("*.jpg"))
    if not images:
        raise SystemExit(f"No images found in {args.raw / 'train' / 'images'}")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    with ThreadPoolExecutor() as pool:
        features = list(pool.map(load_features, images))
        pairs = candidate_pairs(np.stack([f[0] for f in features]), args.neighbours)
        print(f"{len(images)} photos, {len(pairs)} candidate pairs", flush=True)
        inliers = list(pool.map(lambda p: count_inliers(features[p[0]], features[p[1]]), pairs))

    if args.pairs_out:
        with args.pairs_out.open("w", newline="") as f:
            csv.writer(f).writerows([(images[a].stem, images[b].stem, n) for (a, b), n in zip(pairs, inliers)])

    edges = [p for p, n in zip(pairs, inliers) if n >= args.min_inliers]
    groups = connected_groups(len(images), edges)
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "group"])
        writer.writerows((p.stem, g) for p, g in zip(images, groups))

    sizes = Counter(groups)
    print(f"{len(edges)} same-scene pairs -> {len(sizes)} groups")
    print(f"largest groups: {[n for _, n in sizes.most_common(10)]}")
    print(f"photos alone in their group: {sum(n == 1 for n in sizes.values())}")


if __name__ == "__main__":
    main()
