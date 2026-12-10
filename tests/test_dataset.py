import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from uav_thermal_detection.data.dataset import ThermalDetectionDataset, collate_fn

IMAGE_WIDTH = 64
IMAGE_HEIGHT = 48


@pytest.fixture
def images_dir(tmp_path: Path) -> Path:
    imgs_dir = tmp_path / "images"
    imgs_dir.mkdir()
    Image.new("L", (IMAGE_WIDTH, IMAGE_HEIGHT), color=100).save(
        imgs_dir / "first_img.jpg", format="JPEG"
    )
    Image.new("L", (IMAGE_WIDTH, IMAGE_HEIGHT), color=100).save(
        imgs_dir / "second_img.jpg", format="JPEG"
    )
    return imgs_dir


@pytest.fixture
def annotations_path(tmp_path: Path) -> Path:
    ann_dir = tmp_path / "annotations"
    ann_dir.mkdir()
    ann = {
        "images": [
            {
                "id": 1,
                "file_name": "first_img.jpg",
                "width": IMAGE_WIDTH,
                "height": IMAGE_HEIGHT,
            },
            {
                "id": 2,
                "file_name": "second_img.jpg",
                "width": IMAGE_WIDTH,
                "height": IMAGE_HEIGHT,
            },
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 2,
                "bbox": [10, 10, 20, 15],
                "area": 300,
                "iscrowd": 0,
            },
        ],
    }
    ann_path = ann_dir / "annotations.json"
    ann_path.write_text(json.dumps(ann), encoding="utf-8")
    return ann_path


def test_dataset_drop_empty(images_dir: Path, annotations_path: Path) -> None:
    ds_all = ThermalDetectionDataset(images_dir, annotations_path, drop_empty=False)
    ds_non_empty = ThermalDetectionDataset(
        images_dir, annotations_path, drop_empty=True
    )
    assert len(ds_all) == 2
    assert len(ds_non_empty) == 1


def test_dataset_item_format(images_dir: Path, annotations_path: Path) -> None:
    ds = ThermalDetectionDataset(images_dir, annotations_path, drop_empty=False)
    img, target = ds[0]
    assert img.shape == (3, IMAGE_HEIGHT, IMAGE_WIDTH)
    assert img.dtype == torch.float32
    assert target["boxes"].tolist() == [[10.0, 10.0, 30.0, 25.0]]
    assert target["labels"].tolist() == [2]


def test_dataset_empty_image_and_collate(
    images_dir: Path, annotations_path: Path
) -> None:
    ds = ThermalDetectionDataset(images_dir, annotations_path, drop_empty=False)
    _, empty_target = ds[1]
    assert empty_target["boxes"].shape == (0, 4)

    images, targets = collate_fn([ds[0], ds[1]])
    assert len(images) == 2
    assert len(targets) == 2
