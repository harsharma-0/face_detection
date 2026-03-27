from __future__ import annotations

import argparse
import itertools
import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader

from src.data_pipeline import create_dataloaders
from src.model import build_model
from src.utils import AverageMeter, ensure_dir, get_device, load_config, setup_logging


def _extract_embeddings(
    model: nn.Module, loader: DataLoader, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    embedder = model.get_embedder()
    all_embeddings: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            emb = embedder(images)
            all_embeddings.append(emb.cpu())
            all_labels.append(labels)
    return torch.cat(all_embeddings, dim=0), torch.cat(all_labels, dim=0)


def _sample_pairs(
    labels: torch.Tensor, n_pos: int = 1000, n_neg: int = 1000,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    label_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels.tolist()):
        label_to_indices[lbl].append(idx)

    positive_pairs: list[tuple[int, int]] = []
    for indices in label_to_indices.values():
        if len(indices) >= 2:
            positive_pairs.extend(itertools.combinations(indices, 2))
    random.shuffle(positive_pairs)
    positive_pairs = positive_pairs[:n_pos]

    unique_labels = list(label_to_indices.keys())
    negative_pairs: list[tuple[int, int]] = []
    attempts = 0
    while len(negative_pairs) < n_neg and attempts < n_neg * 10:
        l1, l2 = random.sample(unique_labels, 2)
        i1 = random.choice(label_to_indices[l1])
        i2 = random.choice(label_to_indices[l2])
        negative_pairs.append((i1, i2))
        attempts += 1

    return positive_pairs, negative_pairs


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    threshold: float,
) -> dict[str, float]:
    model.eval()
    loss_meter = AverageMeter()

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            loss, _ = model(images, labels)
            loss_meter.update(loss.item(), images.size(0))

    embeddings, labels = _extract_embeddings(model, val_loader, device)
    embeddings = F.normalize(embeddings, p=2, dim=1)

    positive_pairs, negative_pairs = _sample_pairs(labels)
    correct = 0
    total = 0

    for i, j in positive_pairs:
        sim = F.cosine_similarity(embeddings[i].unsqueeze(0), embeddings[j].unsqueeze(0)).item()
        correct += int(sim >= threshold)
        total += 1

    for i, j in negative_pairs:
        sim = F.cosine_similarity(embeddings[i].unsqueeze(0), embeddings[j].unsqueeze(0)).item()
        correct += int(sim < threshold)
        total += 1

    val_accuracy = correct / total if total > 0 else 0.0
    return {"val_accuracy": val_accuracy, "val_loss": loss_meter.avg}


def save_checkpoint(
    model: nn.Module,
    optimizer: AdamW,
    scheduler: CosineAnnealingLR | StepLR,
    epoch: int,
    loss: float,
    path: Path,
) -> None:
    ensure_dir(path.parent)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "loss": loss,
        },
        path,
    )


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: AdamW | None = None,
    scheduler: CosineAnnealingLR | StepLR | None = None,
) -> int:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint["epoch"]


def train(config_path: str) -> None:
    config = load_config(config_path)
    logger = setup_logging(config)
    device = get_device(config)

    t_cfg: dict[str, Any] = config["training"]
    db_cfg: dict[str, Any] = config["database"]

    epochs: int = t_cfg.get("epochs", 60)
    lr: float = t_cfg.get("lr", 1e-3)
    weight_decay: float = t_cfg.get("weight_decay", 5e-4)
    scheduler_name: str = t_cfg.get("scheduler", "cosine")
    step_size: int = t_cfg.get("step_size", 20)
    gamma: float = t_cfg.get("gamma", 0.1)
    clip_norm: float = t_cfg.get("gradient_clip_max_norm", 5.0)
    val_interval: int = t_cfg.get("val_interval", 5)
    ckpt_dir = Path(t_cfg.get("checkpoint_dir", "models/weights"))
    resume_from = t_cfg.get("resume_from")
    threshold: float = db_cfg.get("similarity_threshold", 0.5)

    ensure_dir(ckpt_dir)

    train_loader, val_loader = create_dataloaders(config)

    class_map_path = Path(config["data"]["class_map_path"])
    class_map: dict[str, int] = json.loads(class_map_path.read_text())
    num_classes = len(class_map)

    logger.info("Dataloaders ready — %d training batches, %d val batches, %d classes",
                len(train_loader), len(val_loader), num_classes)

    model = build_model(config, num_classes).to(device)
    logger.info("Model built and moved to %s", device)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if scheduler_name == "cosine":
        scheduler: CosineAnnealingLR | StepLR = CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)

    start_epoch = 0
    if resume_from is not None:
        resume_path = Path(resume_from)
        start_epoch = load_checkpoint(resume_path, model, optimizer, scheduler)
        logger.info("Resumed from checkpoint %s at epoch %d", resume_path, start_epoch)

    best_accuracy = 0.0
    best_val_loss = float("inf")
    patience: int = t_cfg.get("early_stopping_patience", 10)
    epochs_without_improvement = 0
    tb_writer = getattr(logger, "tb_writer", None)

    for epoch in range(start_epoch, epochs):
        model.train()
        loss_meter = AverageMeter()

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            loss, _ = model(images, labels)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            optimizer.step()

            loss_meter.update(loss.item(), images.size(0))

        if len(train_loader) > 0:
            scheduler.step()

        logger.info("Epoch [%d/%d]  train_loss=%.4f  lr=%.6f",
                     epoch + 1, epochs, loss_meter.avg, optimizer.param_groups[0]["lr"])
        if tb_writer is not None:
            tb_writer.add_scalar("train/loss", loss_meter.avg, epoch + 1)
            tb_writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch + 1)

        if (epoch + 1) % val_interval == 0:
            metrics = validate(model, val_loader, device, threshold)
            logger.info("Epoch [%d/%d]  val_loss=%.4f  val_accuracy=%.4f",
                         epoch + 1, epochs, metrics["val_loss"], metrics["val_accuracy"])
            if tb_writer is not None:
                tb_writer.add_scalar("val/loss", metrics["val_loss"], epoch + 1)
                tb_writer.add_scalar("val/accuracy", metrics["val_accuracy"], epoch + 1)

            improved = False
            if metrics["val_accuracy"] > best_accuracy:
                best_accuracy = metrics["val_accuracy"]
                improved = True
            if metrics["val_loss"] < best_val_loss:
                best_val_loss = metrics["val_loss"]
                improved = True

            if improved:
                epochs_without_improvement = 0
                save_checkpoint(model, optimizer, scheduler, epoch + 1, loss_meter.avg,
                                ckpt_dir / "best.pth")
                logger.info("New best model saved (accuracy=%.4f, val_loss=%.4f)",
                            best_accuracy, best_val_loss)
            else:
                epochs_without_improvement += val_interval
                logger.info("No improvement for %d epochs (patience=%d)",
                            epochs_without_improvement, patience)

            if epochs_without_improvement >= patience:
                logger.info("Early stopping triggered at epoch %d", epoch + 1)
                break

        save_checkpoint(model, optimizer, scheduler, epoch + 1, loss_meter.avg,
                        ckpt_dir / "latest.pth")

    save_checkpoint(model, optimizer, scheduler, epochs, loss_meter.avg,
                    ckpt_dir / "final.pth")

    if tb_writer is not None:
        tb_writer.close()

    logger.info("Training complete — best val_accuracy=%.4f", best_accuracy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train drone face recognition model")
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                        help="Path to YAML configuration file")
    args = parser.parse_args()
    train(args.config)
