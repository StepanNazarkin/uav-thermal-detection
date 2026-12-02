import json
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_ANNOTATIONS_DIR = (
    PROJECT_ROOT / "data" / "raw" / "HIT-UAV" / "normal_json" / "annotations"
)
RAW_NORMAL_DIR = PROJECT_ROOT / "data" / "raw" / "HIT-UAV" / "normal_json"
CLEAN_COCO_ANNOTATIONS_DIR = (
    PROJECT_ROOT / "data" / "processed" / "coco" / "annotations"
)
CLEAN_YOLO_DIR = PROJECT_ROOT / "data" / "processed" / "yolo"


def clean_coco_split(raw_json: dict, split_name: str = "") -> dict:
    base_data = raw_json.copy()
    raw_annotations = base_data.pop("annotation")

    cleaned_images = []
    for img in raw_json["images"]:
        new_img = img.copy()
        new_img["file_name"] = new_img.pop("filename")
        cleaned_images.append(new_img)

    cleaned_categories = []
    for cat in raw_json["categories"]:
        if cat["id"] != 4:
            new_cat = cat.copy()
            new_cat["id"] += 1
            cleaned_categories.append(new_cat)

    cleaned_annotations = []
    for ann in raw_annotations:
        if ann["category_id"] != 4:
            new_ann = ann.copy()
            new_ann["category_id"] += 1
            new_ann["iscrowd"] = 0
            cleaned_annotations.append(new_ann)

    before = len(raw_annotations)
    after = len(cleaned_annotations)
    prefix = f"[{split_name}] " if split_name else ""
    print(f"{prefix}Annotations: {before} -> {after} (removed {before - after})")

    return {
        **base_data,
        "images": cleaned_images,
        "categories": cleaned_categories,
        "annotations": cleaned_annotations,
    }


def export_yolo_split(coco_data: dict, split: str) -> None:
    (CLEAN_YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (CLEAN_YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco_data["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    for img in coco_data["images"]:
        if not (CLEAN_YOLO_DIR / "images" / split / img["file_name"]).exists():
            shutil.copy2(
                (RAW_NORMAL_DIR / split / img["file_name"]),
                (CLEAN_YOLO_DIR / "images" / split / img["file_name"]),
            )

        anns = anns_by_image.get(img["id"], [])
        lines = []
        for ann in anns:
            class_id = ann["category_id"] - 1
            x, y, w, h = ann["bbox"]
            x_center = (x + w / 2) / img["width"]
            y_center = (y + h / 2) / img["height"]
            w_norm = w / img["width"]
            h_norm = h / img["height"]
            lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"
            )
        txt_path = (
            CLEAN_YOLO_DIR / "labels" / split / f"{Path(img['file_name']).stem}.txt"
        )
        txt_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )


def main() -> None:
    CLEAN_COCO_ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        data = json.loads(
            (RAW_ANNOTATIONS_DIR / f"{split}.json").read_text(encoding="utf-8")
        )
        cleaned_coco_json = clean_coco_split(data, split)

        (CLEAN_COCO_ANNOTATIONS_DIR / f"{split}.json").write_text(
            json.dumps(cleaned_coco_json, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        export_yolo_split(cleaned_coco_json, split)

    yaml_lines = [
        f"path: {CLEAN_YOLO_DIR.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]
    for cat in cleaned_coco_json["categories"]:
        yaml_lines.append(f"  {cat['id'] - 1}: {cat['name']}")

    (CLEAN_YOLO_DIR / "dataset.yaml").write_text(
        "\n".join(yaml_lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
