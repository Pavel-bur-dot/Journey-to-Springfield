# Отчёт HW3. Journey to Springfield

## Команда
- Участники: Бурачек Павел, Злыднев Дмитрий, Кирпичёв Артемий
- Kaggle-команда: 

## Команды запуска (из каталога hw3/)
```bash
#!/usr/bin/env bash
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
    CONFIG="configs/tuned.yaml"
    WEIGHTS="models/tuned.pt"

    python -m src.tune \
        --config configs/tuned.yaml \
        --data "$DATA_DIR" \
        --out-config "$CONFIG" \
        --out-weights "$WEIGHTS"

elif [ "$MODE" = "train" ]; then
    echo ">>> ЗАПУСК В РЕЖИМЕ TRAIN (обучение по tuned.yaml) <<<"
    CONFIG="configs/tuned.yaml"
    WEIGHTS="models/tuned.pt"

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
  augment: false        # аугментации (crop + flip + ColorJitter) только на train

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
  weights: models/without_augment.pt
  history: reports/history_without_augment.json
  curves: reports/figures/curves_without_augment.png
  ```
Получаем следующие результаты:
![Кривые обучения по умолчанию](figures/curves_without_augment.png)
Видим переобучение, начиная с 6ой эпохи  

Трейн:<br>
лучшая эпоха: 15 val micro-F1 0.8918, время обучения 3.2 мин  

ИНФЕРЕНС:<br>
val accuracy: 0.8918<br>
val micro-F1: 0.8918<br>
val macro-F1: 0.7386 

### 2 Проверим влияние аугментации  
В конфиге установим `augmentation: true`, получим следующие кривые на трейне и метрики:
![Кривые обучения с аугментацией ](figures/curves_baseline.png)

Трейн:<br>
лучшая эпоха: 13 val micro-F1 0.8935, время обучения 3.9 мин  

ИНФЕРЕНС:<br>
val accuracy: 0.8935<br>
val micro-F1: 0.8935<br>
val macro-F1: 0.7086
Вывод: графики на трейне стали выглядеть лучще + метрики выросли -> аугментацию надо включить.

### 3 Подбор шага обучения
Поменяем оптимизатор на 'adamw' и попробуем изменять параметры в этих диапазонах:  
```python
"train.optimizer": ["adamw"],
"train.lr": [0.0003, 0.0005],
"model.dropout": [0.0, 0.15, 0.25],
"train.weight_decay": [0.001]
```
Результаты 6 запусков:  
[Результаты перебора параметров (tuning_lr_exp.csv)](curves_tuned.csv)
лучший вариант :

| run_id | best_val_micro_f1 | best_epoch | time_min | train.optimizer | train.lr | model.dropout | train.weight_decay
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | **0.9090** | 15 | 6.50 | adamw | 0.0005 | 0.15 | 0.001 |

Запустив трейн, увидим следующие кривые:<br>
![Кривые обучения эксп 1](figures/curves_tuned.png)

время обучения 4.2 мин  

ИНФЕРЕНС:<br>
val accuracy: 0.9049<br>
val micro-F1: 0.9049<br>
val macro-F1: 0.7280

Имеем улучшение метрик, попробуем еще пару фишек 
### 4 Увеличим разрешение и количество эпох
Попробуем увеличить разрешение до 96*96 и количество эпох до 25.  
Получим следующие графики на трейне:
![Кривые обучения после увеличения размера фото](figures/curves_final.png)
 
лучшая эпоха 25:<br>
val micro-F1 0.9188, время обучения 13,4 мин  

ОЦЕНКА И ИНФЕРЕНС:<br>
val accuracy: 0.9188<br>
val micro-F1: 0.9188<br>
val macro-F1: 0.7887
## Выводы

В ходе исследования мы последовательно проверяли гипотезы по улучшению качества классификации персонажей:
1. Борьба с переобучением через аугментации: на базовом запуске (img_size: 64, без аугментаций) мы зафиксировали переобучение начиная с 6-й эпохи (val micro-F1 = 0.8918). Мы предположили, что искусственное расширение обучающей выборки (augment: true) поможет сети обобщать признаки, а не запоминать пиксели. Проверка подтвердила гипотезу: кривые обучения сгладились, а val micro-F1 вырос до 0.8935.
2. Регуляризация и подбор шага обучения: далее мы предположили, что замена оптимизатора на AdamW с усиленным штрафом на веса (weight_decay: 0.001), снижение шага обучения (lr) и добавление Dropout2d дополнительно сдержат переобучение. Перебор по сетке показал, что оптимальной является связка lr = 0.0005 и умеренный dropout = 0.15 — это позволило пробить отметку в 0.9090 по val micro-F1.
3. Масштабирование разрешения и длительности обучения: наконец, мы предположили, что сжатие картинок до 64×64 замыливает мелкие детали лиц второстепенных героев (что отражалось в невысоком macro-F1), а 16 эпох недостаточно при включённой регуляризации. Увеличение входного разрешения до 96×96 и числа эпох до 25 дало лучший итоговый результат: val micro-F1 вырос до 0.9188, а val macro-F1 поднялся с 0.7086 до 0.7887 (+8 п.п.), что подтвердило значительный рост качества распознавания даже редких персонажей.