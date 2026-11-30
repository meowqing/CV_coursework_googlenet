# GoogLeNet — классификация изображений

Репозиторий содержит реализацию GoogLeNet для классификации природных и городских сцен, обучение модели, логирование экспериментов в MLflow и API для предсказаний.

## Установка

Клонировать репозиторий:

```bash
git clone https://github.com/meowqing/CV_coursework_googlenet
cd CV_coursework_googlenet
```

Создать и активировать виртуальное окружение:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

Установить зависимости:

```bash
pip install -r requirements.txt
```

## Подготовка данных

Используется датасет [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification).

Скачать архив датасета и поместить его в:

```text
data/raw/intel_image_classification.zip
```

## Обучение

Запустить MLflow и API:

```bash
docker compose up --build -d
```

Запустить обучение выбранного эксперимента из корня репозитория:

```bash
python src/train.py --experiment <название>
```

Доступные эксперименты:

`baseline`, `preprocessing_augmentation`, `batchnorm`, `reduced`, `reduced_2`, `reduced_extra_block`, `reduced_extra_block_2`.

Параметры обучения задаются в `config.json`. Обученные модели и контрольные точки сохраняются в `checkpoints/`.

## MLflow

Интерфейс MLflow доступен по адресу:

http://localhost:5000

В MLflow можно просматривать параметры, метрики и сравнивать результаты экспериментов.

## API

API доступно по адресу:

http://localhost:8000

Swagger UI:

http://localhost:8000/docs

Также в API имеется галлерея с классифицированными изображениями (отображается после загрузки архива пользователем и выполнения предсказания).

Для запуска API необходим обученный checkpoint модели `reduced_2`:

```text
checkpoints/reduced_2/best_model.pt
```

## Остановка сервисов

```bash
docker compose down
```
