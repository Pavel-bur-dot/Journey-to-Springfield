"""Архитектура нашей CNN: ConvBlock и ConvClassifier"""
import torch
from torch import nn


class ConvBlock(nn.Module):
    """Сверточный блок. Две свёртки; после каждой BatchNorm и активация; в конце Dropout2d.
    stride первой свёртки уменьшает картинку, у второй шаг 1."""

    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, padding=1, batch_norm=False,
                 dropout=0.0, activation=nn.ReLU):
        super().__init__()
        norm1 = nn.BatchNorm2d(out_channels) if batch_norm else nn.Identity()
        norm2 = nn.BatchNorm2d(out_channels) if batch_norm else nn.Identity()
        regularizer = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        # вот наши слои CNN
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding), # первый свёрточный слой. 
            norm1, # слой нормализации
            activation(), # слой функции активации
            nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding), # второй свёрточный слой. 
            norm2, # слой нормализации
            activation(), # слой функции активации
            regularizer, # слой прореживания.
        )

    def forward(self, images):
        features = self.layers(images)
        return features


class ConvClassifier(nn.Module):
    """Блоки ConvBlock -> AdaptiveAvgPool2d -> полносвязная голова. На выходе оценки классов (логиты)."""

    def __init__(self, in_channels=3, num_classes=42, num_blocks=2,
                 base_channels=16, channel_multiplier=2, head_sizes=(64,), pool_size=4,
                 stride=2, batch_norm=False, dropout=0.0, activation=nn.ReLU):
        super().__init__()
        blocks = []
        current_channels = in_channels

        for index in range(num_blocks):
            out_channels = base_channels * channel_multiplier ** index
            block = ConvBlock(current_channels, out_channels, stride=stride,
                              batch_norm=batch_norm, dropout=dropout, activation=activation)
            blocks.append(block)
            current_channels = out_channels

        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(pool_size)

        current_channels = current_channels * pool_size * pool_size
        head = [nn.Flatten()]
        for hidden_size in head_sizes:
            head.append(nn.Linear(current_channels, hidden_size))
            head.append(activation())
            current_channels = hidden_size
        head.append(nn.Linear(current_channels, num_classes))
        self.head = nn.Sequential(*head)

    def forward(self, images):
        features = self.blocks(images)
        features = self.pool(features)
        logits = self.head(features)
        return logits


def build_model(cfg, num_classes):
    params = dict(cfg["model"])
    params["head_sizes"] = tuple(params["head_sizes"])
    return ConvClassifier(in_channels=3, num_classes=num_classes, **params)
