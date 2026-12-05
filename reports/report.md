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
![Кривые обучения по умолчанию](figures/curves_start.png)
Видим переобучение, начиная с 6ой эпохи  

Трейн:<br>
лучшая эпоха 13: val micro-F1 0.8744, время обучения 4.5 мин  

ИНФЕРЕНС:<br>
val accuracy: 0.8744<br>
val micro-F1: 0.8744<br>
val macro-F1: 0.7525  

### 2 Подбор шага ообучения
Поменяем оптимизатор на 'adamw' и попробуем изменять параметры в этих диапазонах:  
```python
"train.optimizer": ["adamw"],
"train.lr": [0.0003, 0.0005],
"model.dropout": [0.0, 0.15, 0.25],
"train.weight_decay": [0.001]
```
Результаты 6 запусков:  
[Результаты перебора параметров (tuning_lr_exp.csv)](tuning_lr_exp.csv)
лучший вариант :

| run_id | best_val_micro_f1 | best_epoch | time_min | train.optimizer | train.lr | model.dropout | train.weight_decay |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | **0.9014** | 16 | 3.24 | adamw | 0.0005 | 0.0 | 0.001 |

Запустив трейн, увидим следующие кривые:<br>
![Кривые обучения эксп 1](figures/curves_lr_exp.png)
Имеем улучшение метрик, но скачок увеличился на 9 эпохе.  
### 3 Увеличим разрешение и количество эпох
Попробуем увеличить разрешение до 96*96 и количество эпох до 25.  
Получим следующие графики на трейне:
![Кривые обучения после увеличения размера фото](figures/curves_bigger_size.png)

лучшая эпоха 13:<br>
val micro-F1 0.9157, время обучения 11.1 мин  

ОЦЕНКА И ИНФЕРЕНС:<br>
val accuracy: 0.9157
val micro-F1: 0.9157 
val macro-F1: 0.7765
## Выводы
...
