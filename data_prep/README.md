# Dataset preparation

Turns the raw RDD2022 India data into a dataset YOLO can train on.

## Result

| Split | Photos | No-damage photos | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|---|
| train | 2,505 | 250 | 1,103 | 42 | 1,411 | 2,225 |
| val | 538 | 54 | 216 | 14 | 303 | 444 |
| test | 538 | 54 | 236 | 12 | 307 | 518 |
| **total** | **3,581** | **358** | **1,555** | **68** | **2,021** | **3,187** |

D00 to D40 columns count boxes. Class ids are fixed, do not reorder them:

| id | code | name |
|---|---|---|
| 0 | D00 | longitudinal_crack |
| 1 | D10 | transverse_crack |
| 2 | D20 | alligator_crack |
| 3 | D40 | pothole |

## Train on it

The photos are too large for Git. Get the zip from the team, or rebuild it with the steps below.

```python
from ultralytics import YOLO
YOLO("yolo26n.pt").train(data="path/to/rdd_india_yolo/data.yaml", imgsz=640)
```

Use `val` while tuning. Use `test` only for the final numbers.

## Rebuild it

1. Get the India data. The direct S3 link returned 403 on 30 Dec 2026. The authors' copy on
   [FigShare](https://figshare.com/articles/dataset/21431547) works, but it is a 13 GB zip of all countries.
2. Run, from the repo root:

```bash
pip install -r data_prep/requirements.txt
python data_prep/prepare_dataset.py --raw path/to/India --out path/to/rdd_india_yolo
python data_prep/eda.py --raw path/to/India
python data_prep/check_samples.py --data path/to/rdd_india_yolo --out path/to/check
python -m pytest
```

`scene_groups.csv` is already in the repo. To recreate it, run `group_scenes.py` (several minutes).

## Decisions

- **Dropped codes.** Only D00, D10, D20 and D40 are kept. 1,372 boxes with other codes are dropped.
- **562 photos left out.** Their only labels are dropped codes. They show something on the road, so
  using them as "no damage" photos would teach the model something wrong.
- **10% no-damage photos.** 358 of the 3,921 unlabelled photos are kept. Change it with `--background`.
- **Split by scene, not by file number.** The project guideline says to split in blocks of consecutive
  numbers, because neighbours may show the same road. In the India data the numbers are shuffled:
  photos 1 apart are no more alike than random pairs (median similarity 0.568 and 0.566). Frames of the
  same road were found thousands of numbers apart. Blocks of 50 would leave about 66% of test photos
  with a same-road photo in train (average of 20 random block splits). Here, photos are matched by
  content and each group of matches stays in one split, so no matched pair crosses splits.

## Known limits

- **D10 is very rare:** 68 boxes, 12 of them in test. Its test score will be unreliable.
- **Potholes are small:** the median D40 box covers 0.87% of the photo, so higher `imgsz` is worth testing.
- Scene matching is automatic. It can miss a pair when the view or the light changes a lot.
- In photos that also had dropped codes, that damage is now unlabelled.

## Charts

![Class counts](../reports/dataset/class_counts.png)
![Split balance](../reports/dataset/split_balance.png)
![Box sizes](../reports/dataset/box_sizes.png)
![Photo types](../reports/dataset/photo_types.png)
![Boxes per photo](../reports/dataset/boxes_per_photo.png)

Data: RDD2022, Arya et al., CC BY-SA 4.0.
