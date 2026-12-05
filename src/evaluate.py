"""Оценка сохранённых весов на фиксированной валидации.
python -m src.evaluate --config configs/final.yaml --data data --weights models/final.pt"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score

from src.data import SimpsonsDataset, load_config, load_images, make_loader, split_data
from src.model import build_model
from src.train import choose_device


@torch.inference_mode()
def get_predictions(model, loader, device):
    """eval() + inference_mode(): слои в режиме оценки и без записи градиентов (семинар 12)."""
    model.eval()
    predicted, true = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        predicted += logits.argmax(dim=1).cpu().tolist()
        true += labels.tolist()
    return np.array(true), np.array(predicted)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--figures", default="reports/figures")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = choose_device()

    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]

    # То же разбиение, что при обучении: seed и val_size берутся из конфига
    data_classes, _, _, val_paths, val_labels = split_data(cfg, args.data)
    assert data_classes == classes, "Классы в весах и в данных не совпадают"
    val_images = load_images(val_paths, cfg["data"]["img_size"])
    val_dataset = SimpsonsDataset(val_images, val_labels, checkpoint["mean"], checkpoint["std"])
    val_loader = make_loader(val_dataset, cfg["train"]["batch_size"], shuffle=False, seed=cfg["seed"])

    model = build_model(cfg, len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state"])

    y_true, y_pred = get_predictions(model, val_loader, device)
    print(f"val accuracy: {(y_true == y_pred).mean():.4f}")
    print(f"val micro-F1: {f1_score(y_true, y_pred, average='micro'):.4f}  (совпадает с accuracy)")
    print(f"val macro-F1: {f1_score(y_true, y_pred, average='macro'):.4f}")

    fig_dir = Path(args.figures)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Матрица ошибок
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=90, fontsize=6)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=6)
    ax.set_xlabel("предсказанный класс"); ax.set_ylabel("истинный класс")
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    # Примеры ошибок (первые 16)
    wrong = np.where(y_true != y_pred)[0][:12]
    if len(wrong):
        fig, axes = plt.subplots(3, 4, figsize=(12, 9))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, i in zip(axes.ravel(), wrong):
            ax.imshow(Image.open(val_paths[i]).convert("RGB"))
            ax.set_title(f"true: {classes[y_true[i]]}\npred: {classes[y_pred[i]]}", fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "error_examples.png", dpi=120)
        plt.close(fig)
    print("графики сохранены в", fig_dir)


if __name__ == "__main__":
    main()
