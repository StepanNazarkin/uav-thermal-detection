from pathlib import Path

import torch
from torch.utils.data import DataLoader

from uav_thermal_detection.models.factory import build_model
from uav_thermal_detection.training.engine import evaluate, train_one_epoch

CLASS_NAMES = {
    1: "Person",
    2: "Car",
    3: "Bicycle",
    4: "OtherVehicle",
}


def run_experiment(
    run_name: str,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    checkpoint_dir: Path,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    trainable_backbone_layers: int = 3,
    min_size: int = 640,
    num_epochs: int = 10,
) -> dict:
    checkpoints_dir = Path(checkpoint_dir)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoints_dir / f"{run_name}_best.pt"

    model = build_model(
        model_name=model_name,
        min_size=min_size,
        trainable_backbone_layers=trainable_backbone_layers,
    ).to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_map = -1.0
    best_map_50 = 0.0
    best_epoch = 0
    best_per_class: dict[str, float] = {}
    history: list[dict] = []

    try:
        for epoch in range(1, num_epochs + 1):
            train_loss = train_one_epoch(
                model=model,
                dataloader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
            )
            metrics = evaluate(
                model=model,
                dataloader=val_loader,
                device=device,
            )

            per_class = {
                CLASS_NAMES[int(c)]: round(float(ap), 4)
                for c, ap in zip(metrics["classes"], metrics["map_per_class"])
            }

            print(f"""Epoch {epoch} with train loss: {train_loss:.4f}
            Metrics:
            map_50: {metrics["map_50"].item():.4f}
            map: {metrics["map"].item():.4f}
            map per class: {per_class}""")

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "map_50": metrics["map_50"].item(),
                    "map": metrics["map"].item(),
                    "lr": optimizer.param_groups[0]["lr"],
                    "map_per_class": per_class,
                }
            )
            scheduler.step()

            if metrics["map"].item() > best_map:
                best_map = metrics["map"].item()
                best_map_50 = metrics["map_50"].item()
                best_epoch = epoch
                best_per_class = per_class
                print(f"New best! {best_map}")
                torch.save(
                    {
                        "epoch": epoch,
                        "best_map": best_map,
                        "map_50": metrics["map_50"].item(),
                        "best_per_class": per_class,
                        "model_state_dict": model.state_dict(),
                        "config": {
                            "model_name": model_name,
                            "min_size": min_size,
                            "num_classes": 5,
                        },
                    },
                    ckpt_path,
                )
    finally:
        del model, optimizer, scheduler, scaler
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "run_name": run_name,
        "model_name": model_name,
        "lr": lr,
        "trainable_backbone_layers": trainable_backbone_layers,
        "min_size": min_size,
        "best_epoch": best_epoch,
        "best_map_50": round(best_map_50, 4),
        "best_map": round(best_map, 4),
        "best_per_class": best_per_class,
        "checkpoint": str(ckpt_path),
        "history": history,
    }
