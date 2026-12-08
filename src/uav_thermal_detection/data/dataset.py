import json
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as F


class ThermalDetectionDataset(Dataset):
    def __init__(
        self,
        images_dir: Path,
        annotations_path: Path,
        drop_empty: bool = False,
        transforms=None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.transforms = transforms

        coco_data = json.loads(Path(annotations_path).read_text(encoding="utf-8"))
        self.anns_by_image: dict[int, list[dict]] = {}
        for ann in coco_data["annotations"]:
            self.anns_by_image.setdefault(ann["image_id"], []).append(ann)

        self.images = []
        for img in coco_data["images"]:
            if not drop_empty or img["id"] in self.anns_by_image:
                self.images.append(img)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        img_info = self.images[idx]

        with Image.open(self.images_dir / img_info["file_name"]) as img:
            image = img.convert("RGB")

        anns = self.anns_by_image.get(img_info["id"], [])
        boxes = []
        labels = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])

        if self.transforms is not None:
            image_np = np.array(image)
            transformed = self.transforms(image=image_np, bboxes=boxes, labels=labels)
            if len(transformed["bboxes"]) != 0:
                image = transformed["image"]
                boxes = transformed["bboxes"]
                labels = [int(lbl) for lbl in transformed["labels"]]

        image_tensor = F.to_tensor(image)

        if len(boxes) > 0:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)

        labels_tensor = torch.tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor(img_info["id"], dtype=torch.int64),
        }
        return image_tensor, target


Sample = tuple[torch.Tensor, dict[str, torch.Tensor]]


def get_train_transforms() -> A.Compose:
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.15, contrast_limit=0.15, p=0.5
            ),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.05, 0.05),
                rotate=(-10, 10),
                p=0.3,
            ),
        ],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["labels"],
            min_visibility=0.3,
        ),
    )


def collate_fn(
    batch: list[Sample],
) -> tuple[tuple[torch.Tensor, ...], tuple[dict[str, torch.Tensor], ...]]:
    return tuple(zip(*batch))
