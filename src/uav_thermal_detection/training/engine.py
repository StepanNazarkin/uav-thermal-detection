import torch
from torch import nn
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm.auto import tqdm


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool = True,
) -> float:
    model.train()
    total_loss = 0.0

    for images, targets in tqdm(dataloader, desc="Train", leave=False):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        optimizer.zero_grad()

        with torch.amp.autocast(
            "cuda", dtype=torch.float16, enabled=use_amp and device.type == "cuda"
        ):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> dict:
    model.eval()
    metric = MeanAveragePrecision(class_metrics=True)

    for images, targets in tqdm(dataloader, desc="Val", leave=False):
        images = [img.to(device) for img in images]

        with torch.amp.autocast(
            "cuda", dtype=torch.float16, enabled=use_amp and device.type == "cuda"
        ):
            preds = model(images)

        preds_cpu = [{k: v.cpu() for k, v in p.items()} for p in preds]
        metric.update(preds_cpu, list(targets))

    return metric.compute()
