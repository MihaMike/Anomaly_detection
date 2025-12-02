import numpy as np
import pandas as pd
import polars as pl
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import hdbscan

from models import AEWithEmbeddings


# ====== Числовые и категориальные колонки (как в ноутбуке) ======
# Эти списки — наш "контракт" по структуре данных: что мы ждём от датафрейма.

num_cols = [
    "revenue",
    "expenditure",
    "employees_count",
    "lat",
    "lon",
    "year",
]

cat_cols = [
    "region_code",
    "activity_code_main"
]

# ВНИМАНИЕ:
# Дальше код сделан по-походному, как в ноутбуке:
# он опирается на то, что в модуле уже где-то заданы глобальные:
#
#   - stats_dict (mean/std по num_cols)
#   - region_categories, okved_categories (из обучающего df)
#   - threshold (порог по ошибке реконструкции)
#   - model (обученный AEWithEmbeddings)
#
# Да, это не самый "чистый" DI, но для экспериментов/ресёрча — норм.


# ============================================================
# detect_anomalies — базовый детектор без кластеризации
# ============================================================

def detect_anomalies(df_new_pl: pl.DataFrame) -> pd.DataFrame:
    """
    Простой проход:
      - нормализуем числовые фичи теми же mean/std,
      - кодируем категориальные в id,
      - прогоняем через AEWithEmbeddings,
      - считаем recon_error,
      - отмечаем, кто залез за порог.

    df_new_pl: Polars DataFrame со столбцами
       revenue, expenditure, employees_count, lat, lon, year,
       region_code, activity_code_main

    Возвращает pandas DataFrame:
       исходные поля + recon_error + is_anomaly (True/False)
    """

    # 1. Клонируем, чтобы не трогать оригинальный df
    df_new = df_new_pl.clone()

    # 2. Выкидываем строки, где нет числовых значений — модель их всё равно не съест
    df_new = df_new.drop_nulls(subset=num_cols)

    # 3. Нормируем числовые фичи по тем же stats_dict, что и на обучении
    for c in num_cols:
        df_new = df_new.with_columns(
            (
                (pl.col(c) - stats_dict[f"{c}_mean"]) /
                stats_dict[f"{c}_std"]
            ).alias(c + "_norm")
        )

    num_cols_norm = [c + "_norm" for c in num_cols]

    # 4. В pandas — там проще вертеть категориальные
    pdf_new = df_new.select(
        num_cols_norm + ["region_code", "activity_code_main"]
    ).to_pandas()

    # 5. Маппим region_code и okved в целочисленные id
    #    Если что-то новое/левое — отправляем в "нулевой" класс.

    def region_to_id(r):
        try:
            return region_categories.get_loc(r)
        except KeyError:
            # неизвестный регион → в самый базовый
            return 0

    def okved_to_id(code):
        try:
            return okved_categories.get_loc(code)
        except KeyError:
            return 0

    pdf_new["region_id"] = pdf_new["region_code"].apply(region_to_id).astype("int64")
    pdf_new["okved_id"]  = pdf_new["activity_code_main"].apply(okved_to_id).astype("int64")

    # 6. Готовим входные матрицы под модель
    X_num_new = pdf_new[num_cols_norm].values.astype("float32")
    region_ids_new = pdf_new["region_id"].values.astype("int64")
    okved_ids_new  = pdf_new["okved_id"].values.astype("int64")

    # 7. Гоним через автоэнкодер и считаем ошибку реконструкции
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X_num_new, dtype=torch.float32)
        reg_t = torch.tensor(region_ids_new, dtype=torch.long)
        okv_t = torch.tensor(okved_ids_new, dtype=torch.long)

        reg_e = model.region_emb(reg_t)
        okv_e = model.okved_emb(okv_t)
        x_cat = torch.cat([X_t, reg_e, okv_e], dim=1)

        X_hat = model.decoder(model.encoder(x_cat))

        errors = torch.mean((X_hat - X_t) ** 2, dim=1).cpu().numpy()

    # 8. Складываем всё в итоговый DataFrame
    pdf_out = df_new.to_pandas()  # исходные (сырые) поля
    pdf_out["recon_error"] = errors
    pdf_out["is_anomaly"] = pdf_out["recon_error"] > threshold

    return pdf_out


# ============================================================
# detect_anomalies_with_clustering — "толстый" пайплайн
# ============================================================

def detect_anomalies_with_clustering(df_new_pl: pl.DataFrame) -> pd.DataFrame:
    """
    Здесь уже полный жир:
      - нормализация
      - AEWithEmbeddings
      - recon_error + is_anomaly
      - кластеризация аномалий в латентном пространстве (HDBSCAN)
      - дополнительная кластеризация "жёстких" аномалий по вектору ошибок
      - человеческий label anomaly_type

    Ожидается, что снаружи уже есть:
      - model, stats_dict, num_cols, region_categories, okved_categories, threshold
    """

    # ---------- 1. базовая подготовка ----------
    df = df_new_pl.clone()
    df = df.drop_nulls(subset=num_cols)

    # нормализация числовых
    for c in num_cols:
        df = df.with_columns(
            ((pl.col(c) - stats_dict[f"{c}_mean"]) / stats_dict[f"{c}_std"]).alias(c + "_norm")
        )

    num_cols_norm = [c + "_norm" for c in num_cols]

    # в pandas, чтобы дальше удобнее было с категориями
    pdf = df.select(num_cols_norm + ["region_code", "activity_code_main"]).to_pandas()

    # ---------- 2. маппинг категорий в id ----------
    def region_to_id(r):
        try:
            return region_categories.get_loc(r)
        except KeyError:
            return 0  # "всё незнакомое кидаем в общий первый класс"

    def okved_to_id(code):
        try:
            return okved_categories.get_loc(code)
        except KeyError:
            return 0

    pdf["region_id"] = pdf["region_code"].apply(region_to_id).astype("int64")
    pdf["okved_id"] = pdf["activity_code_main"].apply(okved_to_id).astype("int64")

    X_num = pdf[num_cols_norm].values.astype("float32")
    region_ids = pdf["region_id"].values.astype("int64")
    okved_ids = pdf["okved_id"].values.astype("int64")

    # ---------- 3. прогон через автоэнкодер и recon_error ----------
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X_num, dtype=torch.float32)
        reg_t = torch.tensor(region_ids, dtype=torch.long)
        okv_t = torch.tensor(okved_ids, dtype=torch.long)

        reg_e = model.region_emb(reg_t)
        okv_e = model.okved_emb(okv_t)
        x_cat = torch.cat([X_t, reg_e, okv_e], dim=1)

        z = model.encoder(x_cat)
        X_hat = model.decoder(z)

        recon_errors = torch.mean((X_hat - X_t) ** 2, dim=1).cpu().numpy()

    # собираем базовый результат
    pdf_out = df.to_pandas()
    pdf_out["recon_error"] = recon_errors
    pdf_out["is_anomaly"] = pdf_out["recon_error"] > threshold

    # если аномалий вообще нет — сразу выходим
    if pdf_out["is_anomaly"].sum() == 0:
        pdf_out["anomaly_cluster"] = -1
        pdf_out["anomaly_subcluster"] = np.nan
        pdf_out["anomaly_type"] = "NO_ANOMALY"
        return pdf_out

    # ---------- 4. кластеризация аномалий в latent space ----------
    mask_anom = pdf_out["is_anomaly"].values
    X_num_anom = X_num[mask_anom]
    reg_anom = region_ids[mask_anom]
    okv_anom = okved_ids[mask_anom]

    # считаем латент только для аномалий
    with torch.no_grad():
        X_ta = torch.tensor(X_num_anom, dtype=torch.float32)
        reg_ta = torch.tensor(reg_anom, dtype=torch.long)
        okv_ta = torch.tensor(okv_anom, dtype=torch.long)

        reg_ea = model.region_emb(reg_ta)
        okv_ea = model.okved_emb(okv_ta)
        x_cat_a = torch.cat([X_ta, reg_ea, okv_ea], dim=1)
        latent = model.encoder(x_cat_a).cpu().numpy()

    # PCA → 2D ради удобства HDBSCAN и визуализаций
    pca_lat = PCA(n_components=2, random_state=42)
    latent_2d = pca_lat.fit_transform(latent)

    # HDBSCAN: не просим его заранее задавать количество кластеров
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=20,
        min_samples=10,
        cluster_selection_epsilon=0.0
    )
    cl_labels = clusterer.fit_predict(latent_2d)

    # записываем кластера обратно
    pdf_out.loc[mask_anom, "anomaly_cluster"] = cl_labels
    pdf_out["anomaly_cluster"] = pdf_out["anomaly_cluster"].fillna(-2).astype(int)

    # ---------- 5. дополнительная детализация для cluster = -1 ----------
    # тут живут самые "жёсткие" аномалии, которые не вписались ни в один плотный кластер
    mask_hard = (pdf_out["is_anomaly"].values) & (pdf_out["anomaly_cluster"].values == -1)
    if mask_hard.sum() > 0:
        X_num_hard = X_num[mask_hard]
        reg_hard = region_ids[mask_hard]
        okv_hard = okved_ids[mask_hard]

        with torch.no_grad():
            Xt_h = torch.tensor(X_num_hard, dtype=torch.float32)
            regt_h = torch.tensor(reg_hard, dtype=torch.long)
            okvt_h = torch.tensor(okv_hard, dtype=torch.long)

            reg_eh = model.region_emb(regt_h)
            okv_eh = model.okved_emb(okvt_h)
            x_cat_h = torch.cat([Xt_h, reg_eh, okv_eh], dim=1)

            Xhat_h = model.decoder(model.encoder(x_cat_h))

        # считаем ошибку пофичево — чтобы понять, из-за каких признаков всё ломается
        feat_err = (Xhat_h - Xt_h) ** 2
        feat_err = feat_err.cpu().numpy()

        err_cols = ["err_revenue","err_expend","err_employees","err_lat","err_lon","err_year"]
        df_err = pd.DataFrame(feat_err, columns=err_cols)

        # нормализуем вектор ошибок перед PCA/кластеризацией
        sc = StandardScaler()
        err_scaled = sc.fit_transform(df_err)

        # PCA для ошибок
        pca_err = PCA(n_components=2, random_state=42)
        err_2d = pca_err.fit_transform(err_scaled)

        # HDBSCAN уже внутри "жёсткого" кластера
        clusterer2 = hdbscan.HDBSCAN(
            min_cluster_size=5,
            min_samples=3,
            cluster_selection_epsilon=0.0
        )
        sub_labels = clusterer2.fit_predict(err_2d)

        # сохраняем subcluster для этих точек
        pdf_out.loc[mask_hard, "anomaly_subcluster"] = sub_labels
    else:
        pdf_out["anomaly_subcluster"] = np.nan

    # ---------- 6. человекочитаемый тип аномалии ----------
    def classify_anomaly(row):
        if not row["is_anomaly"]:
            return "NORMAL"

        cl = int(row["anomaly_cluster"])

        # -1 — традиционно "шум" у HDBSCAN
        if cl == -1:
            sc = row.get("anomaly_subcluster", np.nan)
            try:
                sc = int(sc)
            except (TypeError, ValueError):
                sc = -2

            # Ниже — твоя логика расшифровки подкластеров
            if sc == -1:
                return "SUPER_ANOMALY_MULTIMODAL"
            elif sc == 1:
                return "EMPLOYEES_DRIVEN_ANOMALY"
            elif sc == 0:
                return "MILD_RARE_TYPE_ANOMALY"
            else:
                return "HARD_ANOMALY_OTHER"

        if cl == 0:
            return "SOFT_STRUCTURE_ANOMALY"
        if cl == 1:
            return "HIGH_SCALE_ANOMALY"

        return "ANOMALY_OTHER"

    pdf_out["anomaly_type"] = pdf_out.apply(classify_anomaly, axis=1)

    return pdf_out


# ============================================================
# Более общий pipeline: preprocess_raw + detect_anomalies_from_raw
# ============================================================

def preprocess_raw(df_pl):
    """
    Лёгкий препроцесс для "сырых" данных из CSV/Parquet:
      - выкидываем NaN по числовым фичам
      - кодируем категориальные в id
      - нормализуем num_cols через StandardScaler

    Возвращаем:
      - df_norm — нормализованный pandas DataFrame
      - scaler — тот самый StandardScaler (если вдруг надо потом).
    """
    df = df_pl.to_pandas()

    df = df.dropna(subset=num_cols)

    df["region_id"] = df["region_code"].astype("category").cat.codes
    df["okved_id"] = df["activity_code_main"].astype("category").cat.codes

    scaler = StandardScaler()
    df_norm = df.copy()
    df_norm[[f"{c}_norm" for c in num_cols]] = scaler.fit_transform(df[num_cols])

    return df_norm, scaler


def detect_anomalies_from_raw(df_pl, model, threshold=None):
    """
    "Энд-ту-энд" вариант:
      сырые данные → нормализация → прогон через модель → аномалии.

    Подходит, если:
      - хотим быстро прогнать CSV/партишны
      - не хотим заморачиваться с отдельно сохранённым stats_dict и т.п.
    """
    df_norm, scaler = preprocess_raw(df_pl)

    X = df_norm[[f"{c}_norm" for c in num_cols]].values.astype("float32")
    region_ids = df_norm["region_id"].values.astype("int64")
    okved_ids = df_norm["okved_id"].values.astype("int64")

    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X)
        reg_t = torch.tensor(region_ids)
        okv_t = torch.tensor(okved_ids)

        reg_e = model.region_emb(reg_t)
        okv_e = model.okved_emb(okv_t)

        x_cat = torch.cat([X_t, reg_e, okv_e], dim=1)

        latent = model.encoder(x_cat)
        X_hat = model.decoder(latent)

        errors = torch.mean((X_hat - X_t) ** 2, dim=1).cpu().numpy()

    # если порог не дали — расчитаем сами по квантилю
    if threshold is None:
        threshold = np.percentile(errors, 99.5)

    is_anom = errors > threshold

    df_out = df_norm.copy()
    df_out["recon_error"] = errors
    df_out["is_anomaly"] = is_anom

    df_anom = df_out[df_out["is_anomaly"]].copy()

    # если аномалий достаточно — чуть поиграемся в кластеризацию
    if len(df_anom) > 5:
        latent_np = latent.cpu().numpy()[is_anom]

        tsne_2d = TSNE(n_components=2, perplexity=10).fit_transform(latent_np)
        clusterer = hdbscan.HDBSCAN(min_cluster_size=5)
        labels = clusterer.fit_predict(tsne_2d)

        df_anom["anomaly_cluster"] = labels
    else:
        df_anom["anomaly_cluster"] = -1

    return df_out, df_anom

