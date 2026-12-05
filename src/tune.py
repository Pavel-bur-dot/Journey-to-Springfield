import argparse
import copy
import itertools
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.data import (AugmentedSimpsonsDataset, SimpsonsDataset, channel_statistics,
                      load_config, load_images, make_augmentation, make_loader, split_data)
from src.model import build_model
from src.train import choose_device, fit_model, make_optimizer, seed_everything
from src.train import choose_device, fit_model, make_optimizer, plot_curves, seed_everything

# Список параметров для перебора (меняй под свои гипотезы)
PARAM_GRID = {
    "train.optimizer": ["adamw"],
    "train.lr": [0.0003, 0.0005],
    "model.dropout": [0.0, 0.15, 0.25],
    "train.weight_decay": [0.001],
}


def set_nested(cfg, key_path, value):
    keys = key_path.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d[k]
    d[keys[-1]] = value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out-weights", default="models/best_tuned.pt")
    parser.add_argument("--out-config", default="configs/best_tuned.yaml")
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    device = choose_device()
    seed = base_cfg["seed"]
    size = base_cfg["data"]["img_size"]

    # Читаем данные 1 раз для всех экспериментов
    classes, train_paths, train_labels, val_paths, val_labels = split_data(base_cfg, args.data)
    train_images = load_images(train_paths, size)
    val_images = load_images(val_paths, size)
    mean, std = channel_statistics(train_images)
    val_dataset = SimpsonsDataset(val_images, val_labels, mean, std)

    keys = list(PARAM_GRID.keys())
    combinations = list(itertools.product(*PARAM_GRID.values()))
    print(f"Устройство: {device} | Всего запусков: {len(combinations)}")

    results = []
    best_overall_score = -1.0
    best_overall_state = None
    best_overall_cfg = None

    for run_id, values in enumerate(combinations, 1):
        cfg = copy.deepcopy(base_cfg)
        run_params = dict(zip(keys, values))
        for k, v in run_params.items():
            set_nested(cfg, k, v)

        print(f"\n--- Запуск {run_id}/{len(combinations)}: {run_params} ---")
        seed_everything(seed)

        if cfg["data"]["augment"]:
            train_ds = AugmentedSimpsonsDataset(
                train_images, train_labels, mean, std, make_augmentation(size, mean, std)
            )
        else:
            train_ds = SimpsonsDataset(train_images, train_labels, mean, std)

        train_loader = make_loader(train_ds, cfg["train"]["batch_size"], shuffle=True, seed=seed)
        val_loader = make_loader(val_dataset, cfg["train"]["batch_size"], shuffle=False, seed=seed)

        model = build_model(cfg, len(classes)).to(device)
        optimizer = make_optimizer(model, cfg["train"])
        best_state, history, seconds = fit_model(
            model, train_loader, val_loader, optimizer, cfg["train"]["epochs"], device
        )

        best_epoch = max(history, key=lambda h: h["val_micro_f1"])
        score = best_epoch["val_micro_f1"]


        # Запоминаем абсолютного чемпиона среди всех запусков
        if score > best_overall_score:
            best_overall_score = score
            best_overall_state = best_state
            best_overall_cfg = cfg
            best_overall_history = history

        results.append({
            "run_id": run_id,
            "best_val_micro_f1": round(score, 4),
            "best_epoch": best_epoch["epoch"],
            "time_min": round(seconds / 60, 2),
            **run_params
        })

    # Сохраняем веса и конфиг лучшей модели в том же формате, что и train.py
    Path(args.out_weights).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": best_overall_state,
        "classes": classes,
        "mean": mean.tolist(),
        "std": std.tolist()
    }, args.out_weights)

    Path(args.out_config).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_config, "w", encoding="utf-8") as f:
        yaml.safe_dump(best_overall_cfg, f, allow_unicode=True, sort_keys=False)

    df = pd.DataFrame(results).sort_values(by="best_val_micro_f1", ascending=False)
    Path("reports").mkdir(parents=True, exist_ok=True)
    df.to_csv("reports/tuning_results.csv", index=False)
    plot_curves(best_overall_history, best_overall_cfg["output"]["curves"])

    print("\n=== ИТОГИ ЭКСПЕРИМЕНТОВ ===")
    print(df.to_string(index=False))
    print(f"\nЛучший конфиг сохранён в: {args.out_config}")
    print(f"Лучшие веса сохранены в: {args.out_weights}")


if __name__ == "__main__":
    main()
