import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "data_prep"))
from prepare_dataset import Photo, read_xml, select_photos, split_by_group, to_yolo

BOX = ("D40", 0.0, 0.0, 10.0, 10.0)


def test_to_yolo_known_box():
    # India_000067: D20 box (46, 495)-(676, 619) in a 720x720 photo
    assert to_yolo(("D20", 46, 495, 676, 619), 720, 720) == "2 0.501389 0.773611 0.875000 0.172222"


def test_to_yolo_rejects_box_outside_image():
    with pytest.raises(ValueError):
        to_yolo(("D00", 10, 10, 800, 20), 720, 720)


def test_read_xml_drops_other_codes(tmp_path):
    def obj(code):
        return (f"<object><name>{code}</name><bndbox><xmin>1</xmin><ymin>2</ymin>"
                "<xmax>3</xmax><ymax>4</ymax></bndbox></object>")

    xml = tmp_path / "a.xml"
    xml.write_text(f"<annotation><size><width>720</width><height>720</height></size>{obj('D40')}{obj('D44')}</annotation>")
    photo = read_xml(xml)
    assert photo.boxes == (("D40", 1, 2, 3, 4),)
    assert photo.other_codes == 1


def test_select_photos_leaves_out_photos_with_only_dropped_codes():
    damaged = [Photo(f"d{i}", 720, 720, (BOX,), 0) for i in range(9)]
    clean = [Photo(f"c{i}", 720, 720, (), 0) for i in range(5)]
    other = [Photo("other", 720, 720, (), 2)]
    kept = select_photos(damaged + clean + other, background_share=0.10, seed=1)
    assert len(kept) == 10
    assert "other" not in {p.stem for p in kept}


def test_split_never_breaks_a_group():
    photos = [Photo(f"p{i}", 720, 720, (BOX,), 0) for i in range(300)]
    group_of = {p.stem: i // 3 for i, p in enumerate(photos)}
    split_of = split_by_group(photos, group_of, seed=1, tries=5)
    for g in range(100):
        assert len({split_of[f"p{i}"] for i in range(g * 3, g * 3 + 3)}) == 1
    assert set(split_of.values()) == {"train", "val", "test"}
