"""Инференс на тесте и CSV для Kaggle.
python -m src.predict --config configs/final.yaml --data data --weights models/final.pt --output submission.csv"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import SimpsonsDataset, load_config, load_images, make_loader
from src.model import build_model
from src.train import choose_device


@torch.inference_mode()
def predict_classes(model, loader, device):
    model.eval()
    predicted = []
    for images, _ in loader:
        predicted += model(images.to(device)).argmax(dim=1).cpu().tolist()
    return predicted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--sample", default=None, help="путь к sample_submission.csv")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = choose_device()

    # Id и порядок строк берём из sample_submission; Id = имя файла в test/testset
    sample_path = args.sample or Path(args.data) / "sample_submission.csv"
    sample = pd.read_csv(sample_path, dtype={"Id": str})
    test_dir = Path(args.data) / "test" / "testset"
    test_paths = [str(test_dir / name) for name in sample["Id"]]
    missing = [p for p in test_paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"Нет {len(missing)} тестовых файлов, например {missing[0]}. "
                                "Id из sample_submission должен совпадать с именем файла.")

    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    model = build_model(cfg, len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state"])

    test_images = load_images(test_paths, cfg["data"]["img_size"])
    # Меток у теста нет: подставляем нули, чтобы использовать тот же Dataset
    test_dataset = SimpsonsDataset(test_images, np.zeros(len(test_images)), checkpoint["mean"], checkpoint["std"])
    test_loader = make_loader(test_dataset, cfg["train"]["batch_size"], shuffle=False, seed=cfg["seed"])

    predicted = predict_classes(model, test_loader, device)

    submission = sample.copy()
    submission["Expected"] = [classes[i] for i in predicted]
    submission.to_csv(args.output, index=False)
    print(f"{args.output}: {len(submission)} строк")


if __name__ == "__main__":
    main()
