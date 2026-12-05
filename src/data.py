"""Данные: чтение картинок, разбиение train/val, Dataset и аугментации."""
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2
from tqdm.auto import tqdm

IMG_EXT = {".jpg", ".jpeg", ".png"}


def load_config(path):
    """берем и делаем словарь из параметров"""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_classes(data_dir):
    """Собираем названия папок-классов. sorted() позволяет присваивать определенному персонажу конкртеное число"""
    train_dir = Path(data_dir) / "train" / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Не найдена папка {train_dir}. Ожидается data/train/train/<класс>/")
    return sorted(p.name for p in train_dir.iterdir() if p.is_dir())


def get_samples(data_dir, classes):
    """Списки с путями ко всем обучающим картинкам и номерам их классов."""
    train_dir = Path(data_dir) / "train" / "train"
    paths, labels = [], []
    for index, name in enumerate(classes):
        for path in sorted((train_dir / name).iterdir()):
            if path.suffix.lower() in IMG_EXT:
                paths.append(str(path))
                labels.append(index)
    return paths, labels


def split_data(cfg, data_dir):
    """Стратифицированное разбиение train/test"""
    classes = get_classes(data_dir)
    paths, labels = get_samples(data_dir, classes)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths, labels, test_size=cfg["data"]["val_size"], stratify=labels, random_state=cfg["seed"])
    return classes, train_paths, np.array(train_labels), val_paths, np.array(val_labels)


def load_images(paths, img_size):
    """Читает картинки и приводит к размеру img_size x img_size. Результат: uint8 массив N x H x W x 3 (HWC)."""
    images = np.empty((len(paths), img_size, img_size, 3), dtype=np.uint8)
    for i, path in enumerate(tqdm(paths, desc="Читаем картинки", leave=False)):
        image = Image.open(path).convert("RGB").resize((img_size, img_size))
        images[i] = np.asarray(image)
    return images

# Важная херня с осреднением RGB: вычитают среднее значение по датасету и делят на разброс/
def channel_statistics(images, chunk=1000):
    """Среднее и стандартное отклонение каждого канала RGB (значения 0..1). Считаем только по train."""
    total, total_sq, count = np.zeros(3), np.zeros(3), 0
    for start in range(0, len(images), chunk):
        part = images[start:start + chunk].astype(np.float64) / 255
        total += part.sum(axis=(0, 1, 2))
        total_sq += (part ** 2).sum(axis=(0, 1, 2))
        count += part.shape[0] * part.shape[1] * part.shape[2]
    mean = total / count
    std = np.sqrt(total_sq / count - mean ** 2)
    return mean.astype(np.float32), std.astype(np.float32)


class SimpsonsDataset(Dataset):
    """Как CIFARDataset из семинара 11: HWC uint8 -> CHW float, деление на 255, нормировка по каналам."""

    def __init__(self, images, labels, mean, std):
        self.images = images
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.mean = torch.as_tensor(mean).reshape(3, 1, 1)
        self.std = torch.as_tensor(std).reshape(3, 1, 1)

    def __len__(self):
        length = len(self.labels)
        return length

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index].copy())
        image = image.permute(2, 0, 1).float() / 255
        image = (image - self.mean) / self.std
        label = self.labels[index]
        return image, label


class AugmentedSimpsonsDataset(SimpsonsDataset):
    """Как AugmentedCIFARDataset: случайные преобразования до нормализации, только для train."""

    def __init__(self, images, labels, mean, std, transform):
        super().__init__(images, labels, mean, std)
        self.transform = transform

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index].copy()).permute(2, 0, 1)
        image = self.transform(image)
        label = self.labels[index]
        return image, label


def make_augmentation(img_size, mean, std):
    """Функция аугментации - всячески каверкаем картинки, чтобы побесить модельку и подготовить к нежданичкам"""
    return v2.Compose([
        v2.RandomCrop(img_size, padding=4, padding_mode="reflect"), # вокруг картинки дорисовывается 
                                                                    # рамка в 4 пикселя, затем из этого увеличенного 
                                                                    # квадрата вырезается случайный кусок 96x96. 
                                                                    # Персонаж смещается влево, вправо, вверх или вниз.
        v2.RandomHorizontalFlip(0.5), # случайное зеркальное отражение
        v2.ColorJitter(brightness=0.3, contrast=0.3), # Случайно делает кадр чуть темнее, светлее или контрастнее
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean.tolist(), std.tolist()),
    ])


def make_loader(dataset, batch_size, shuffle, seed):
    """Создаёт DataLoader для нарезки датасета на батчи."""
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator, num_workers=0)
