import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = PROJECT_ROOT / "data" / "processed" / "yolo" / "dataset.yaml"
DEFAULT_RUN_DIR = PROJECT_ROOT / "checkpoints" / "train_runs"
DEFAULT_EXPORT_PATH = PROJECT_ROOT / "checkpoints" / "best_yolo.pt"
METRICS_PATH = PROJECT_ROOT / "outputs" / "train_metrics.json"

yolo_config = {
    "run_name": "yolo11s_800_ep50",
    "model_name": "yolo11",
    "weights": "yolo11s.pt",
    "imgsz": 800,
    "optimizer": "AdamW",
    "lr0": 0.0005,
    "batch": 8,
    "epochs": 50,
}


def train(
    run_name: str,
    imgsz: int,
    lr0: float,
    batch: int,
    epochs: int,
    output: Path = DEFAULT_EXPORT_PATH,
) -> dict[str, Any]:
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            "Data not found. Firstly run download_dataset.py and prepare_dataset.py"
        )
    print(f"\n=== Running {run_name} ===")
    yolo_project_dir = DEFAULT_RUN_DIR
    yolo_data_yaml = str(DATA_YAML)

    model = YOLO(yolo_config["weights"])
    model.train(
        data=yolo_data_yaml,
        name=run_name,
        imgsz=imgsz,
        lr0=lr0,
        batch=batch,
        epochs=epochs,
        optimizer=yolo_config.get("optimizer", "auto"),
        cos_lr=True,
        project=str(yolo_project_dir),
        exist_ok=True,
        seed=RANDOM_STATE,
        workers=4,
    )

    best_ckpt = yolo_project_dir / run_name / "weights" / "best.pt"
    best_model = YOLO(str(best_ckpt))
    val_metrics = best_model.val(data=yolo_data_yaml, split="val", imgsz=imgsz)
    test_metrics = best_model.val(data=yolo_data_yaml, split="test", imgsz=imgsz)
    res = {
        "run_name": run_name,
        "model_name": yolo_config["model_name"],
        "weights": yolo_config["weights"],
        "imgsz": imgsz,
        "lr": lr0,
        "epochs": epochs,
        "best_map_50_val": round(float(val_metrics.box.map50), 4),
        "best_map_val": round(float(val_metrics.box.map), 4),
        "best_per_class_val": {
            name: round(float(ap), 4)
            for name, ap in zip(
                ["Person", "Car", "Bicycle", "OtherVehicle"], val_metrics.box.maps
            )
        },
        "best_map_50_test": round(float(test_metrics.box.map50), 4),
        "best_map_test": round(float(test_metrics.box.map), 4),
        "best_per_class_test": {
            name: round(float(ap), 4)
            for name, ap in zip(
                ["Person", "Car", "Bicycle", "OtherVehicle"], test_metrics.box.maps
            )
        },
        "checkpoint": str(best_ckpt),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))

    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_ckpt, output)

    del model, best_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--run_name", default=None)
    parser.add_argument("--imgsz", type=int, default=yolo_config["imgsz"])
    parser.add_argument("--lr0", type=float, default=yolo_config["lr0"])
    parser.add_argument("-b", "--batch", type=int, default=yolo_config["batch"])
    parser.add_argument("-e", "--epochs", type=int, default=yolo_config["epochs"])
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_EXPORT_PATH)

    args = parser.parse_args()
    if args.run_name is None:
        weights_name = yolo_config["weights"][:-3]
        args.run_name = f"{weights_name}_{args.imgsz}_ep{args.epochs}"
    train(**vars(args))


if __name__ == "__main__":
    main()
