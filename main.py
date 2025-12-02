import polars as pl
import torch
import pickle
from pathlib import Path

import anomaly_detection as ad   # наш модуль с detect_* функциями
from models import AEWithEmbeddings


# Тут просто складываем все пути в одном месте, чтобы потом не искать по коду.
ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "ae_with_embeddings.pt"
STATS_PATH = ARTIFACTS_DIR / "stats_dict.pkl"
CATS_PATH = ARTIFACTS_DIR / "categories.pkl"
THRESHOLD_PATH = ARTIFACTS_DIR / "threshold.txt"

# Откуда читаем данные и куда складываем результат
DATA_PATH = Path("panel_small.parquet")
OUTPUT_PATH = Path("anomalies_result.csv")


def load_artifacts():
    """
    Подтягиваем всё, что нужно модели, чтобы она не чувствовала себя потерянной:
      - stats_dict: mean/std для числовых колонок
      - region_categories / okved_categories: словари категорий
      - threshold: порог аномалии
      - веса модели AEWithEmbeddings

    А потом аккуратно прокидываем всё это внутрь anomaly_detection (ad),
    потому что его функции ожидают эти объекты как "глобальные".
    """

    # --- 1. Статистики нормализации ---
    with open(STATS_PATH, "rb") as f:
        stats_dict = pickle.load(f)

    # --- 2. Категории для регионов и ОКВЭДов ---
    with open(CATS_PATH, "rb") as f:
        cats = pickle.load(f)
        region_categories = cats["region_categories"]
        okved_categories = cats["okved_categories"]

    # --- 3. Порог аномалии ---
    with open(THRESHOLD_PATH, "r") as f:
        threshold = float(f.read().strip())

    # --- 4. Инициализируем модель и грузим веса ---
    n_regions = len(region_categories)
    n_okved = len(okved_categories)
    input_dim = len(ad.num_cols)  # ["revenue", ..., "year"] — берем список прямо из anomaly_detection

    model = AEWithEmbeddings(
        num_input_dim=input_dim,
        n_regions=n_regions,
        n_okved=n_okved,
    )

    state = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state)

    # --- 5. Прокидываем всё в anomaly_detection как "конфиг" ---
    # Да, это не самый DI-перфекционистский подход, но для проекта-демки на GitHub более чем ок.
    ad.stats_dict = stats_dict
    ad.region_categories = region_categories
    ad.okved_categories = okved_categories
    ad.threshold = threshold
    ad.model = model


def main():
    # 1) Читаем данные
    print(f"[main] Reading data from {DATA_PATH} ...")
    df_pl = pl.read_parquet(DATA_PATH)

    # 2) Грузим модель и все вспомогательные артефакты
    print("[main] Loading artifacts (model, stats, categories, threshold) ...")
    load_artifacts()

    # 3) Запускаем детекцию аномалий с кластеризацией
    print("[main] Running anomaly detection with clustering ...")
    result = ad.detect_anomalies_with_clustering(df_pl)

    # 4) Немного агрегированного репорта в консоль
    n_total = len(result)
    n_anom = int(result["is_anomaly"].sum())
    print(f"[main] Total rows: {n_total}")
    print(f"[main] Anomalies:  {n_anom}")

    if n_anom > 0:
        print("[main] Top 10 anomalies by recon_error:")
        print(
            result[result["is_anomaly"]]
            .sort_values("recon_error", ascending=False)
            .head(10)[
                [
                    "revenue",
                    "expenditure",
                    "employees_count",
                    "recon_error",
                    "anomaly_type",
                ]
            ]
        )
    else:
        print("[main] No anomalies found with current threshold.")

    # 5) Сохраняем полный результат в CSV — чтобы потом крутить/фильтровать где угодно
    print(f"[main] Saving full result to {OUTPUT_PATH} ...")
    result.to_csv(OUTPUT_PATH, index=False)
    print("[main] Done. 🚀")


if __name__ == "__main__":
    # Классический питоновский "вход" — чтобы скрипт можно было и импортировать, и запускать как main.
    main()
