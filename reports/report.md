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
else
    echo "Ошибка: неизвестный режим '$MODE'. Укажи 'tune' или 'train'."
    exit 1
fi

# 3. Оценка победителя и генерация submission.csv
echo ">>> ОЦЕНКА И ИНФЕРЕНС <<<"
python -m src.evaluate --config "$CONFIG" --data "$DATA_DIR" --weights "$WEIGHTS"
python -m src.predict --config "$CONFIG" --data "$DATA_DIR" --weights "$WEIGHTS" --output submission.csv

```

## Эксперименты
Первый запуск с параметрами по умолчанию, получаем следующие результаты:
![Кривые обучения](reports/figures/curves_start.png)




## Выводы
...
