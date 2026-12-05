"""Обучение
Запуск из hw3/: python -m src.train --config configs/best_tuned.yaml --data data"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import matplotlib
from sklearn.metrics import f1_score
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from src.data import (AugmentedSimpsonsDataset, SimpsonsDataset, channel_statistics, load_config,
                      load_images, make_augmentation, make_loader, split_data)
from src.model import build_model


def seed_everything(seed):
    """Замораживаем через сид"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device():
    """Выбираем вычислитель/ускоритель"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device):
    """Дожидаемся конца вычислений на ускорителе, чтобы время замерялось честно."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def make_optimizer(model, train_cfg):
    name, lr, wd = train_cfg["optimizer"], train_cfg["lr"], train_cfg["weight_decay"]
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    if name == "nesterov":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    raise ValueError(f"неизвестный оптимизатор: {name}")


def train_epoch(model, loader, optimizer, criterion, device):
    """Одна эпоха обучения по всем картинкам. Возвращает средний train-loss."""
    model.train()
    loss_sum = 0.0
    count = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True) # обнуляем градиенты
        logits = model(images) # forward
        loss = criterion(logits, labels) # высчитывается loss
        loss.backward() # backward
        optimizer.step() # регулируем веса

        loss_sum += loss.item() * len(labels)
        count += len(labels)

    mean_loss = loss_sum / count
    return mean_loss


@torch.inference_mode()
# декоратор: cейчас мы не учимся, просто проверяем.
# граф вычислений не строится для backward. 
# Это экономит до половины памяти видеокарты и ускоряет проверку.
def validate(model, loader, criterion, device):
    """Loss и micro-F1 на валидации. При одном классе на объект accuracy = micro-F1."""
    model.eval()
    loss_sum = 0.0
    count = 0
    all_preds = []
    all_targets = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)

        loss_sum += criterion(logits, labels).item() * len(labels)
        count += len(labels)

        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        all_targets.extend(labels.cpu().tolist())

    mean_loss = loss_sum / count
    micro_f1 = f1_score(all_targets, all_preds, average="micro")
    return mean_loss, micro_f1


def fit_model(model, train_loader, val_loader, optimizer, epochs, device):
    """Обучает epochs эпох; возвращает лучшие по val-accuracy (= micro-F1) веса, историю и время."""
    criterion = nn.CrossEntropyLoss()
    history = []
    best_micro_f1 = -1.0
    best_state = None
    synchronize(device)
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        # тренировка на всем трейне
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        # валидация без обновления весов
        val_loss, val_micro_f1 = validate(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "val_micro_f1": val_micro_f1})

        if val_micro_f1 > best_micro_f1:
            best_micro_f1 = val_micro_f1
            best_state = copy.deepcopy(model.state_dict())
        print(f"{epoch:2}: train={train_loss:.3f}, val={val_loss:.3f}, micro-f1={val_micro_f1:.3f}")

    model.load_state_dict(best_state)
    model.eval()
    synchronize(device)
    seconds = time.perf_counter() - started
    return best_state, history, seconds


def plot_curves(history, path):
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    ax[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("эпоха"); ax[0].legend()
    ax[1].plot(epochs, [h["best_micro_f1"] for h in history], label="val")
    ax[1].set_title("val micro-F1"); ax[1].set_xlabel("эпоха"); ax[1].legend()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"]
    size = cfg["data"]["img_size"]
    t = cfg["train"]
    device = choose_device()
    seed_everything(seed)
    print("PyTorch", torch.__version__, "|", device)

    # Данные: разбиение, чтение картинок, статистики каналов только по train
    classes, train_paths, train_labels, val_paths, val_labels = split_data(cfg, args.data)
    train_images = load_images(train_paths, size)
    val_images = load_images(val_paths, size)
    mean, std = channel_statistics(train_images)
    print(f"классов: {len(classes)}, train: {len(train_images)}, val: {len(val_images)}")
    print("Средние RGB:", mean.round(3), "| std:", std.round(3))

    if cfg["data"]["augment"]:
        train_dataset = AugmentedSimpsonsDataset(train_images, train_labels, mean, std,
                                                 make_augmentation(size, mean, std))
    else:
        train_dataset = SimpsonsDataset(train_images, train_labels, mean, std)
    val_dataset = SimpsonsDataset(val_images, val_labels, mean, std)
    train_loader = make_loader(train_dataset, t["batch_size"], shuffle=True, seed=seed)
    val_loader = make_loader(val_dataset, t["batch_size"], shuffle=False, seed=seed)

    # Модель и оптимизатор
    seed_everything(seed)
    model = build_model(cfg, len(classes)).to(device)
    print("Параметры:", sum(p.numel() for p in model.parameters()))
    optimizer = make_optimizer(model, t)

    best_state, history, seconds = fit_model(model, train_loader, val_loader, optimizer, t["epochs"], device)
    best_epoch = max(history, key=lambda h: h["val_micro_f1"])
    print(f"лучшая эпоха {best_epoch['epoch']}: val micro-F1 {best_epoch['val_micro_f1']:.4f}, "
      f"время обучения {seconds / 60:.1f} мин")


    # Сохраняем веса вместе с классами и статистиками нормировки: они нужны для evaluate и predict
    weights_path = Path(cfg["output"]["weights"])
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": best_state, "classes": classes,
                "mean": mean.tolist(), "std": std.tolist()}, weights_path)

    hist_path = Path(cfg["output"]["history"])
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump({"best_epoch": best_epoch["epoch"], "best_val_micro_f1": best_epoch["val_micro_f1"],
           "train_time_sec": seconds, "history": history}, f, indent=2)

    plot_curves(history, cfg["output"]["curves"])


if __name__ == "__main__":
    main()
