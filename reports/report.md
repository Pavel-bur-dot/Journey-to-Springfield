# Отчёт HW3. Journey to Springfield

## Команда
- Участники: Бурачек Павел, Злыднев Дмитрий, Кирпичёв Артемий
- Kaggle-команда: 

## Команды запуска (из каталога hw3/)
```bash
#!/usr/bin/env bash
set -e

# === ВЫБОР РЕЖИМА ===
# "tune"  — прогнать сетку параметров, найти лучший yaml и сохранить его
# "train" — обучить модель с нуля на заранее подобранном configs/best_tuned.yaml
MODE="train"

# 1. Установка зависимостей и загрузка данных
python -m pip install -q -r requirements.txt kaggle kagglehub
export DATA_DIR=$(python -c "import kagglehub; print(kagglehub.competition_download('mipt-dafe-ml-2026-simpsons'))")
echo "$DATA_DIR"

# 2. Логика запуска в зависимости от режима
if [ "$MODE" = "tune" ]; then
    echo ">>> ЗАПУСК В РЕЖИМЕ ПОДБОРА ГИПЕРПАРАММЕТРОВ <<<"
    CONFIG="configs/best_tuned.yaml"
    WEIGHTS="models/best_tuned.pt"

    python -m src.tune \
        --config configs/final.yaml \
        --data "$DATA_DIR" \
        --out-config "$CONFIG" \
        --out-weights "$WEIGHTS"

elif [ "$MODE" = "train" ]; then
    echo ">>> ЗАПУСК В РЕЖИМЕ TRAIN (обучение по best_tuned.yaml) <<<"
    CONFIG="configs/best_tuned.yaml"
    WEIGHTS="models/final.pt"

    python -m src.train \
        --config "$CONFIG" \
        --data "$DATA_DIR"
fi
# 3. Оценка победителя и генерация submission.csv
echo ">>> ОЦЕНКА И ИНФЕРЕНС <<<"
python -m src.evaluate --config "$CONFIG" --data "$DATA_DIR" --weights "$WEIGHTS"
python -m src.predict --config "$CONFIG" --data "$DATA_DIR" --weights "$WEIGHTS" --output submission.csv

```

## Эксперименты
### 1 Первый запуск с параметрами по умолчанию:
```python
# Конфиг с гиперпарамметрами
name: e1_cnn_noaug
seed: 42

data:
  val_size: 0.2        # доля данных на валидацию (стратифицированное разбиение)
  img_size: 64         # все картинки приводятся к 96x96
  augment: true        # аугментации (crop + flip + ColorJitter) только на train

model:                 # параметры ConvClassifier
  num_blocks: 4        # число блоков ConvBlock; каждый уменьшает картинку в 2 раза (stride=2)
  base_channels: 64    # каналов в первом блоке
  channel_multiplier: 2   # во сколько раз растёт число каналов с каждым блоком: 32 -> 64 -> 128 -> 256
  head_sizes: [128]    # скрытые слои полносвязной головы
  pool_size: 2         # AdaptiveAvgPool2d перед головой
  stride: 2
  batch_norm: true
  dropout: 0.0         # Dropout2d внутри блоков

train:
  epochs: 16
  batch_size: 128
  optimizer: adam      # adam, adamw, sgd или nesterov
  lr: 0.001
  weight_decay: 0.0001

output:
  weights: models/final.pt
  history: reports/history_final.json
  curves: reports/figures/curves_final.png
  ```
Получаем следующие результаты:
![Кривые обучения](figures/curves_start.png)

лучшая эпоха 16: val micro-F1 0.8999, время обучения 8.2 мин

### 2 
## Выводы
...
