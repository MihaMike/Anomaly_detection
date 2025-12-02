

# ===============================================================
#  SAVE ARTIFACTS (MODEL + STATS + CATEGORIES + THRESHOLD)
#  Этот блок вставляется В САМЫЙ КОНЕЦ research_original.py
# ===============================================================
import polars as pl

df = pl.read_parquet("panel_small.parquet")
df.head()
print(df.shape)

df.describe()

# 2) Определяем числовые признаки для нормализации
num_cols = [
    "revenue",
    "expenditure",
    "employees_count",
    "lat",
    "lon",
    "year"
]
# 3) Считаем статистики: среднее и стандартное отклонение
stats = df.select([
    pl.col(c).mean().alias(f"{c}_mean") for c in num_cols
] + [
    pl.col(c).std().alias(f"{c}_std") for c in num_cols
])

# Преобразуем в словарь
stats_dict = stats.to_dicts()[0]

print("Статистики:")
for k, v in stats_dict.items():
    print(f"{k}: {v}")
# 4) Нормализация: (x - mean) / std
df_norm = df.with_columns([
    (
        (pl.col(c) - stats_dict[f"{c}_mean"]) / stats_dict[f"{c}_std"]
    ).alias(c + "_norm")
    for c in num_cols
])
# 5) Проверяем качество нормализации
df_norm.select([c + "_norm" for c in num_cols]).describe()
# 6) Собираем датасет для AutoEncoder (только нормализованные фичи)
ae_features = [c + "_norm" for c in num_cols]
df_ae = df_norm.select(ae_features)

print(df_ae.head())
print("Форма данных для нейросети:", df_ae.shape)
# 7) Превращаем в numpy-массив
X = df_ae.to_numpy()
print("X shape:", X.shape)

import polars as pl
import numpy as np

# 1) Загружаем parquet
df = pl.read_parquet("panel_small.parquet")

# Числовые колонки
num_cols = [
    "revenue",
    "expenditure",
    "employees_count",
    "lat",
    "lon",
    "year",
]

# 2) Убираем строки, где есть null в этих числовых колонках
df = df.drop_nulls(subset=num_cols)
print("После drop_nulls:", df.shape)

# 3) Считаем mean/std по этим колонкам
stats = df.select(
    [pl.col(c).mean().alias(f"{c}_mean") for c in num_cols]
    + [pl.col(c).std().alias(f"{c}_std") for c in num_cols]
)
stats_dict = stats.to_dicts()[0]
print("Статистики:")
for k, v in stats_dict.items():
    print(f"{k}: {v}")

# 4) Нормализуем: (x - mean) / std
df_norm = df.with_columns(
    [
        ((pl.col(c) - stats_dict[f"{c}_mean"]) / stats_dict[f"{c}_std"]).alias(
            c + "_norm"
        )
        for c in num_cols
    ]
)

# 5) Берём только нормализованные фичи
ae_features = [c + "_norm" for c in num_cols]
df_ae = df_norm.select(ae_features)

print("df_ae shape:", df_ae.shape)

# 6) В numpy
X = df_ae.to_numpy()

print("Есть NaN до очистки?", np.isnan(X).any())

# 7) Подстраховка: заменяем NaN/inf на 0 и обрезаем адские выбросы
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
X = np.clip(X, -10, 10)  # обрежем z-score до [-10, 10]

print("Есть NaN после очистки?", np.isnan(X).any())
print("min по столбцам:", X.min(axis=0))
print("max по столбцам:", X.max(axis=0))
print("X shape:", X.shape)

pip install torch

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

X_tensor = torch.tensor(X, dtype=torch.float32)

dataset = TensorDataset(X_tensor)
loader = DataLoader(dataset, batch_size=256, shuffle=True)

class AutoEncoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat

input_dim = X.shape[1]
model = AutoEncoder(input_dim)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

n_epochs = 30
losses = []

for epoch in range(n_epochs):
    model.train()
    epoch_loss = 0.0

    for (batch,) in loader:
        optimizer.zero_grad()
        output = model(batch)
        loss = criterion(output, batch)

        if torch.isnan(loss):
            print("NaN в loss, остановка на эпохе", epoch + 1)
            break

        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    epoch_loss /= len(loader)
    losses.append(epoch_loss)
    print(f"Epoch {epoch+1}/{n_epochs}, loss={epoch_loss:.6f}")

import torch
import numpy as np

model.eval()
with torch.no_grad():
    X_tensor = torch.tensor(X, dtype=torch.float32)
    X_hat = model(X_tensor).numpy()

errors = np.mean((X - X_hat)**2, axis=1)   # MSE по признакам
errors.shape
import matplotlib.pyplot as plt

plt.hist(errors, bins=100)
plt.xlabel("Reconstruction error")
plt.ylabel("Count")
plt.title("Distribution of reconstruction error")
plt.show()
threshold = np.percentile(errors, 99)   # 1% самых странных
threshold
anomaly_idx = np.where(errors > threshold)[0]
len(anomaly_idx)
# добавим колонку с ошибкой
df_with_err = df.with_columns(
    pl.Series("recon_error", errors)
)

# топ-аномалии по убыванию ошибки
df_anom = df_with_err.sort("recon_error", descending=True)

df_anom.head(20)

import polars as pl
import numpy as np

df = pl.read_parquet("panel_small.parquet")

num_cols = [
    "revenue",
    "expenditure",
    "employees_count",
    "lat",
    "lon",
    "year",
]

# 1) Убираем строки, где нет числовых значений
df = df.drop_nulls(subset=num_cols)
print("После drop_nulls:", df.shape)

# 2) Нормализация
stats = df.select(
    [pl.col(c).mean().alias(f"{c}_mean") for c in num_cols]
    + [pl.col(c).std().alias(f"{c}_std") for c in num_cols]
)
stats_dict = stats.to_dicts()[0]

df_norm = df.with_columns([
    ((pl.col(c) - stats_dict[f"{c}_mean"]) / stats_dict[f"{c}_std"]).alias(c + "_norm")
    for c in num_cols
])

# 3) В pandas + категориальные
pdf = df_norm.select(
    [c + "_norm" for c in num_cols] + ["region_code", "activity_code_main"]
).to_pandas()

# ВАЖНО: убираем NaN в категориальных
pdf = pdf.dropna(subset=["region_code", "activity_code_main"]).reset_index(drop=True)

# Категории → коды
pdf["region_id"] = pdf["region_code"].astype("category").cat.codes
pdf["okved_id"] = pdf["activity_code_main"].astype("category").cat.codes

# На всякий случай убираем отрицательные индексы, если вдруг остались
mask = (pdf["region_id"] >= 0) & (pdf["okved_id"] >= 0)
pdf = pdf[mask].reset_index(drop=True)

# Размеры словарей для эмбеддингов
n_regions = int(pdf["region_id"].max()) + 1
n_okved = int(pdf["okved_id"].max()) + 1

print("n_regions:", n_regions, "n_okved:", n_okved)

num_cols_norm = [c + "_norm" for c in num_cols]

X_num = pdf[num_cols_norm].values.astype("float32")
region_ids = pdf["region_id"].values.astype("int64")
okved_ids = pdf["okved_id"].values.astype("int64")

X_num.shape, region_ids.shape, okved_ids.shape

num_cols_norm = [c + "_norm" for c in num_cols]

X_num = pdf[num_cols_norm].values.astype("float32")
region_ids = pdf["region_id"].values.astype("int64")
okved_ids = pdf["okved_id"].values.astype("int64")

X_num.shape, region_ids.shape, okved_ids.shape

import torch
from torch.utils.data import Dataset, DataLoader

class CompanyDataset(Dataset):
    def __init__(self, X_num, region_ids, okved_ids):
        self.X_num = torch.tensor(X_num, dtype=torch.float32)
        self.region_ids = torch.tensor(region_ids, dtype=torch.long)
        self.okved_ids = torch.tensor(okved_ids, dtype=torch.long)

    def __len__(self):
        return self.X_num.shape[0]

    def __getitem__(self, idx):
        return self.X_num[idx], self.region_ids[idx], self.okved_ids[idx]

dataset = CompanyDataset(X_num, region_ids, okved_ids)
loader = DataLoader(dataset, batch_size=256, shuffle=True)

"""с эмбеддингами"""

import torch.nn as nn
import torch.optim as optim

class AEWithEmbeddings(nn.Module):
    def __init__(self, num_input_dim, n_regions, n_okved,
                 emb_dim_region=4, emb_dim_okved=8):
        super().__init__()
        # эмбеддинги
        self.region_emb = nn.Embedding(n_regions, emb_dim_region)
        self.okved_emb = nn.Embedding(n_okved, emb_dim_okved)

        total_in = num_input_dim + emb_dim_region + emb_dim_okved

        # encoder / decoder
        self.encoder = nn.Sequential(
            nn.Linear(total_in, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, num_input_dim),
        )

    def forward(self, x_num, region_id, okved_id):
        reg_e = self.region_emb(region_id)      # (batch, emb_dim_region)
        okv_e = self.okved_emb(okved_id)        # (batch, emb_dim_okved)
        x = torch.cat([x_num, reg_e, okv_e], dim=1)
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat

input_dim = X_num.shape[1]
model = AEWithEmbeddings(input_dim, n_regions, n_okved)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

n_epochs = 30
losses = []

for epoch in range(n_epochs):
    model.train()
    epoch_loss = 0.0

    for Xb, regb, okvb in loader:
        optimizer.zero_grad()
        X_hat = model(Xb, regb, okvb)
        loss = criterion(X_hat, Xb)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    epoch_loss /= len(loader)
    losses.append(epoch_loss)
    print(f"Epoch {epoch+1}/{n_epochs}, loss={epoch_loss:.6f}")

model.eval()
with torch.no_grad():
    X_tensor = torch.tensor(X_num, dtype=torch.float32)
    regions_t = torch.tensor(region_ids, dtype=torch.long)
    okved_t = torch.tensor(okved_ids, dtype=torch.long)
    X_hat = model(X_tensor, regions_t, okved_t)

errors = ((X_hat - X_tensor) ** 2).mean(dim=1).numpy()
pdf["recon_error"] = errors
pdf.sort_values("recon_error", ascending=False).head(20)

import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

plt.figure(figsize=(10,6))
sns.histplot(pdf["recon_error"], bins=200, log_scale=True)
plt.title("Распределение reconstruction error (log scale)")
plt.xlabel("recon_error")
plt.ylabel("count")
plt.show()

threshold = pdf["recon_error"].quantile(0.995)

anomalies = pdf[pdf["recon_error"] > threshold].copy()
normal     = pdf[pdf["recon_error"] <= threshold].copy()

print("Порог:", threshold)
print("Аномалий найдено:", len(anomalies))
anomalies.sort_values("recon_error", ascending=False).head(20)

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# 0. Исходные данные:
# pdf       – pandas DataFrame с колонкой 'recon_error' и нормализованными фичами
# X_num     – numpy (n_samples, n_num_features)
# region_ids, okved_ids – numpy (n_samples,)
# model     – обученный AEWithEmbeddings

# =========================
# 1. Выбираем аномалии по порогу
# =========================

# можно менять квантиль: 0.99, 0.995, 0.999 и т.д.
threshold = pdf["recon_error"].quantile(0.995)
print("Порог аномалии:", threshold)

mask_anom = pdf["recon_error"] > threshold

pdf_anom = pdf[mask_anom].copy().reset_index(drop=True)
anom_idx = np.where(mask_anom.values)[0]

X_num_anom = X_num[anom_idx]
region_ids_anom = region_ids[anom_idx]
okved_ids_anom = okved_ids[anom_idx]

print("Число аномалий:", len(pdf_anom))

# =========================
# 2. Считаем latent-вектора для аномалий
# =========================

model.eval()
with torch.no_grad():
    X_t = torch.tensor(X_num_anom, dtype=torch.float32)
    reg_t = torch.tensor(region_ids_anom, dtype=torch.long)
    okv_t = torch.tensor(okved_ids_anom, dtype=torch.long)

    # руками собираем вход в encoder: числовые + эмбеддинги
    reg_e = model.region_emb(reg_t)
    okv_e = model.okved_emb(okv_t)
    x_cat = torch.cat([X_t, reg_e, okv_e], dim=1)

    latent = model.encoder(x_cat).cpu().numpy()

print("latent shape:", latent.shape)

# =========================
# 3. PCA до 2D для визуализации/кластеризации
# =========================

pca = PCA(n_components=2, random_state=42)
latent_2d = pca.fit_transform(latent)
print("latent_2d shape:", latent_2d.shape)

# =========================
# 4. Кластеризация HDBSCAN
# =========================

# если hdbscan не установлен — раскомментируй:
# !pip install hdbscan

import hdbscan

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=20,      # можно подбирать
    min_samples=10,           # тоже
    cluster_selection_epsilon=0.0
)

labels = clusterer.fit_predict(latent_2d)
pdf_anom["cluster"] = labels

print("Распределение по кластерам:")
print(pdf_anom["cluster"].value_counts())

# =========================
# 5. Статистика по кластерам
# =========================

cols_for_stats = [
    "revenue_norm",
    "expenditure_norm",
    "employees_count_norm",
    "lat_norm",
    "lon_norm",
    "year_norm",
    "recon_error",
]

for c in sorted(pdf_anom["cluster"].unique()):
    sub = pdf_anom[pdf_anom["cluster"] == c]
    print("\n=== Cluster", c, f"(n={len(sub)}) ===")
    print(sub[cols_for_stats].describe())

# =========================
# 6. Визуализация кластеров в 2D
# =========================

plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    latent_2d[:, 0],
    latent_2d[:, 1],
    c=labels,
    cmap="tab10",
    s=10,
    alpha=0.8
)
plt.colorbar(scatter, label="cluster")
plt.title("Аномалии в latent space (PCA 2D + HDBSCAN)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.tight_layout()
plt.show()

import numpy as np
import torch
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import hdbscan
import matplotlib.pyplot as plt

# ====== 0. Выбираем -1 кластер из прошлого результата ======

df_m1 = pdf_anom[pdf_anom["cluster"] == -1].reset_index(drop=True)
idx_m1 = df_m1.index.values

print("Число точек в cluster -1:", len(df_m1))

# ====== 1. Берём их индексы в общем массиве ======

# mask cluster -1 в исходном наборе аномалий
mask_m1 = pdf_anom["cluster"].values == -1

X_num_m1 = X_num_anom[mask_m1]
reg_m1 = region_ids_anom[mask_m1]
okv_m1 = okved_ids_anom[mask_m1]

# ====== 2. Генерируем реконструкции, чтобы получить per-feature error ======

model.eval()
with torch.no_grad():
    Xt = torch.tensor(X_num_m1, dtype=torch.float32)
    regt = torch.tensor(reg_m1, dtype=torch.long)
    okvt = torch.tensor(okv_m1, dtype=torch.long)

    reg_e = model.region_emb(regt)
    okv_e = model.okved_emb(okvt)
    x_cat = torch.cat([Xt, reg_e, okv_e], dim=1)

    Xhat = model.decoder(model.encoder(x_cat))

# ====== 3. Per-feature error ======

feature_error = (Xhat - Xt)**2
feature_error = feature_error.cpu().numpy()

col_names = ["err_revenue","err_expend","err_employees","err_lat","err_lon","err_year"]
df_err = pd.DataFrame(feature_error, columns=col_names)

print("Пример ошибок:")
print(df_err.head())

# ====== 4. Нормализация ошибок ======

sc = StandardScaler()
err_scaled = sc.fit_transform(df_err)

# ====== 5. PCA (до 2D для визуализации, до 5D для кластеризации) ======

pca = PCA(n_components=2, random_state=42)
err_2d = pca.fit_transform(err_scaled)

print("err_2d shape:", err_2d.shape)

# ====== 6. HDBSCAN поверх feature-error ======

clusterer2 = hdbscan.HDBSCAN(
    min_cluster_size=5,
    min_samples=3,
    cluster_selection_epsilon=0.0
)

labels2 = clusterer2.fit_predict(err_2d)

df_m1["subcluster"] = labels2

print("Распределение подкластеров внутри cluster -1:")
print(df_m1["subcluster"].value_counts())

# ====== 7. Визуализация ======

plt.figure(figsize=(8,6))
plt.scatter(err_2d[:,0], err_2d[:,1], c=labels2, cmap="tab10", s=20)
plt.colorbar(label="subcluster")
plt.title("Подкластеры внутри cluster -1 (feature-error clustering)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()

# ====== 8. Анализ каждого подкластера ======

for c in sorted(df_m1["subcluster"].unique()):
    sub = df_m1[df_m1["subcluster"] == c]
    print("\n=== Subcluster", c, "(n =", len(sub), ") ===")

    # средние ошибки по признакам
    print("Средние ошибки по признакам:")
    print(df_err.iloc[sub.index].mean())

"""Структура аномалий, выявленная моделью

После обучения автоэнкодера и расчёта ошибки реконструкции были выделены 192 аномальных объекта. Их последующая кластеризация в латентном пространстве выявила три основных типа аномалий:

Cluster –1 — Extreme Outliers

Самая аномальная группа. Эти компании имеют экстремальные значения по выручке, расходам, числу сотрудников или географии и сильно выбиваются из общей статистики. HDBSCAN помечает их как «шум», так как они не формируют плотных подгрупп.

Cluster 0 — Soft / Borderline Anomalies

Компании, чьи значения лишь слегка отклоняются от нормы. Это пограничные случаи, попавшие в хвост распределения. Они близки к обычным объектам и имеют низкий уровень ошибки реконструкции.

Cluster 1 — High-Scale Systematic Anomalies

Крупные компании с устойчивыми отклонениями по масштабу: повышенная выручка и расходы при относительно умеренном числе сотрудников. Они не являются экстремальными выбросами, но заметно отличаются от «массового» поведения.

Детализация внутри самого аномального кластера (cluster –1)

Чтобы понять структуру самых сильных выбросов, внутри cluster –1 была проведена дополнительная кластеризация по вкладу ошибок отдельных признаков. Это позволило выделить три чёткие подгруппы:

Subcluster –1 — Super Anomalies (Multimodal Outliers)

Аномалии, в которых модель испытывает большие ошибки сразу по нескольким признакам: выручке, числу сотрудников, геолокации, году.
Это наиболее значимые выбросы, полностью не совпадающие ни с одним типичным паттерном. Часто такие объекты отражают ошибки данных или уникальные, трудно моделируемые компании.

Subcluster 1 — Employees-Driven Anomalies

Аномалии, обусловленные главным образом несоответствием числа сотрудников финансовым или географическим признакам.
Характерны случаи «много выручки — мало сотрудников» или обратные сценарии. Такие объекты формируют отдельную устойчивую группу.

Subcluster 0 — Mild Rare-Type Anomalies

Лёгкие, но редкие аномалии: низкие ошибки по признакам, но нетипичные комбинации характеристик, из-за которых объекты не подходят ни под один плотный подкластер.

"""

import pandas as pd

# 1) Числовые колонки, которые нормализовали
num_cols = [
    "revenue",
    "expenditure",
    "employees_count",
    "lat",
    "lon",
    "year",
]

# 2) Сохраняем статистики нормализации (они у тебя уже есть как stats_dict)
# stats_dict = {
#   "revenue_mean": ...,
#   "revenue_std": ...,
#   ...
# }

# 3) Словари категорий (по обучающей выборке)
region_categories = pdf["region_code"].astype("category").cat.categories
okved_categories  = pdf["activity_code_main"].astype("category").cat.categories

# 4) Порог аномалии (у тебя он уже был посчитан)
threshold = pdf["recon_error"].quantile(0.995)

print("Кол-во регионов:", len(region_categories))
print("Кол-во ОКВЭД:", len(okved_categories))
print("Порог аномалии:", threshold)

import polars as pl
import torch
import numpy as np
import pandas as pd

def detect_anomalies(df_new_pl: pl.DataFrame) -> pd.DataFrame:
    """
    df_new_pl: Polars DataFrame со столбцами
       revenue, expenditure, employees_count, lat, lon, year,
       region_code, activity_code_main

    Возвращает pandas DataFrame с колонками:
       ... (все исходные) + recon_error + is_anomaly (True/False)
    """

    # --- 1. Копируем, чтобы не портить оригинал ---
    df_new = df_new_pl.clone()

    # --- 2. Удаляем строки с пропусками в числовых колонках ---
    df_new = df_new.drop_nulls(subset=num_cols)

    # --- 3. Нормализация числовых признаков по обучающим mean/std ---
    for c in num_cols:
        df_new = df_new.with_columns(
            (
                (pl.col(c) - stats_dict[f"{c}_mean"]) /
                stats_dict[f"{c}_std"]
            ).alias(c + "_norm")
        )

    num_cols_norm = [c + "_norm" for c in num_cols]

    # --- 4. Переводим в pandas для удобства работы с категориями ---
    pdf_new = df_new.select(
        num_cols_norm + ["region_code", "activity_code_main"]
    ).to_pandas()

    # --- 5. Маппинг region_code и activity_code_main в id по обучающим словарям ---

    # region_id
    def region_to_id(r):
        try:
            return region_categories.get_loc(r)
        except KeyError:
            # неизвестный регион → отправляем в "0-й" (самый частый/первый)
            return 0

    # okved_id
    def okved_to_id(code):
        try:
            return okved_categories.get_loc(code)
        except KeyError:
            return 0

    pdf_new["region_id"] = pdf_new["region_code"].apply(region_to_id).astype("int64")
    pdf_new["okved_id"]  = pdf_new["activity_code_main"].apply(okved_to_id).astype("int64")

    # --- 6. Формируем numpy-массивы для модели ---
    X_num_new = pdf_new[num_cols_norm].values.astype("float32")
    region_ids_new = pdf_new["region_id"].values.astype("int64")
    okved_ids_new  = pdf_new["okved_id"].values.astype("int64")

    # --- 7. Прогоняем через автоэнкодер ---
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

    # --- 8. Собираем финальный DataFrame с флагом аномалии ---
    pdf_out = df_new.to_pandas()  # исходные (ненормированные) поля
    pdf_out["recon_error"] = errors
    pdf_out["is_anomaly"] = pdf_out["recon_error"] > threshold

    return pdf_out

import polars as pl
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import hdbscan


def detect_anomalies_with_clustering(df_new_pl: pl.DataFrame) -> pd.DataFrame:
    """
    Полный цикл:
      - нормализация
      - прогон через автоэнкодер с эмбеддингами
      - расчёт recon_error
      - флаг is_anomaly
      - кластеризация аномалий в latent space (HDBSCAN)
      - доп. кластеризация самых жёстких аномалий по per-feature error
      - текстовый тип аномалии

    Важно: предполагается, что в окружении уже есть:
      - model (AEWithEmbeddings)
      - stats_dict (mean/std для num_cols)
      - num_cols = ["revenue","expenditure","employees_count","lat","lon","year"]
      - region_categories, okved_categories (из обучающего df)
      - threshold (порог аномалии по recon_error)
    """

    # ---------- 1. базовая подготовка ----------
    df = df_new_pl.clone()
    df = df.drop_nulls(subset=num_cols)

    # нормализуем числовые признаки
    for c in num_cols:
        df = df.with_columns(
            ((pl.col(c) - stats_dict[f"{c}_mean"]) / stats_dict[f"{c}_std"]).alias(c + "_norm")
        )

    num_cols_norm = [c + "_norm" for c in num_cols]

    # в pandas для работы с категориями
    pdf = df.select(num_cols_norm + ["region_code", "activity_code_main"]).to_pandas()

    # ---------- 2. маппинг категорий в id ----------
    def region_to_id(r):
        try:
            return region_categories.get_loc(r)
        except KeyError:
            return 0  # неизвестный регион → в 0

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

    # собираем исходные поля + ошибки
    pdf_out = df.to_pandas()
    pdf_out["recon_error"] = recon_errors
    pdf_out["is_anomaly"] = pdf_out["recon_error"] > threshold

    # если аномалий нет — сразу выходим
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

    with torch.no_grad():
        X_ta = torch.tensor(X_num_anom, dtype=torch.float32)
        reg_ta = torch.tensor(reg_anom, dtype=torch.long)
        okv_ta = torch.tensor(okv_anom, dtype=torch.long)

        reg_ea = model.region_emb(reg_ta)
        okv_ea = model.okved_emb(okv_ta)
        x_cat_a = torch.cat([X_ta, reg_ea, okv_ea], dim=1)
        latent = model.encoder(x_cat_a).cpu().numpy()

    # PCA → 2D
    pca_lat = PCA(n_components=2, random_state=42)
    latent_2d = pca_lat.fit_transform(latent)

    # HDBSCAN по latent
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=20,
        min_samples=10,
        cluster_selection_epsilon=0.0
    )
    cl_labels = clusterer.fit_predict(latent_2d)

    # кладём кластера в общий df
    pdf_out.loc[mask_anom, "anomaly_cluster"] = cl_labels
    pdf_out["anomaly_cluster"] = pdf_out["anomaly_cluster"].fillna(-2).astype(int)

    # ---------- 5. подробная типизация внутри cluster = -1 ----------
    # берём только аномалии с кластером -1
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

        feat_err = (Xhat_h - Xt_h) ** 2
        feat_err = feat_err.cpu().numpy()

        err_cols = ["err_revenue","err_expend","err_employees","err_lat","err_lon","err_year"]
        df_err = pd.DataFrame(feat_err, columns=err_cols)

        # нормализуем ошибки
        sc = StandardScaler()
        err_scaled = sc.fit_transform(df_err)

        # PCA до 2D
        pca_err = PCA(n_components=2, random_state=42)
        err_2d = pca_err.fit_transform(err_scaled)

        # HDBSCAN по ошибкам
        clusterer2 = hdbscan.HDBSCAN(
            min_cluster_size=5,
            min_samples=3,
            cluster_selection_epsilon=0.0
        )
        sub_labels = clusterer2.fit_predict(err_2d)

        # запишем subcluster в те же строки
        pdf_out.loc[mask_hard, "anomaly_subcluster"] = sub_labels
    else:
        pdf_out["anomaly_subcluster"] = np.nan

    # ---------- 6. текстовый тип аномалии ----------
    def classify_anomaly(row):
        if not row["is_anomaly"]:
            return "NORMAL"

        cl = int(row["anomaly_cluster"])

        # если это самый "жёсткий" кластер
        if cl == -1:
            sc = row.get("anomaly_subcluster", np.nan)
            try:
                sc = int(sc)
            except (TypeError, ValueError):
                sc = -2

            if sc == -1:
                return "SUPER_ANOMALY_MULTIMODAL"
            elif sc == 1:
                return "EMPLOYEES_DRIVEN_ANOMALY"
            elif sc == 0:
                return "MILD_RARE_TYPE_ANOMALY"
            else:
                return "HARD_ANOMALY_OTHER"

        # более мягкие кластера
        if cl == 0:
            return "SOFT_STRUCTURE_ANOMALY"
        if cl == 1:
            return "HIGH_SCALE_ANOMALY"

        return "ANOMALY_OTHER"

    pdf_out["anomaly_type"] = pdf_out.apply(classify_anomaly, axis=1)

    return pdf_out

import polars as pl

df_new_pl = pl.read_parquet("panel_small.parquet")

result = detect_anomalies_with_clustering(df_new_pl)

print("Всего строк:", len(result))
print("Аномалий:", result["is_anomaly"].sum())

result[result["is_anomaly"]].head()
         # показать первые 5 строк

import numpy as np
import pandas as pd
import polars as pl
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
import hdbscan


# ============================================================
# 1. Подготовка: какие признаки использовать
# ============================================================

num_cols = [
    "revenue",
    "expenditure",
    "employees_count",
    "lat",
    "lon",
    "year"
]

cat_cols = [
    "region_code",
    "activity_code_main"
]


# ============================================================
# 2. Функция нормализации и кодирования категорий
# ============================================================

def preprocess_raw(df_pl):
    """Принимает сырой polars DataFrame, возвращает:
       - df_norm — нормализованный pandas
       - region_ids, okved_ids — numpy (int64)
       - scaler — чтобы в будущем применять такой же"""

    df = df_pl.to_pandas()

    # Чистим NaN
    df = df.dropna(subset=num_cols)

    # Категории → ID
    df["region_id"] = df["region_code"].astype("category").cat.codes
    df["okved_id"] = df["activity_code_main"].astype("category").cat.codes

    # Нормализация числовых признаков
    scaler = StandardScaler()
    df_norm = df.copy()
    df_norm[[f"{c}_norm" for c in num_cols]] = scaler.fit_transform(df[num_cols])

    return df_norm, scaler


# ============================================================
# 3. Функция прогона через автоэнкодер + кластеризация
# ============================================================

def detect_anomalies_from_raw(df_pl, model, threshold=None):
    """
    Полный pipeline: сырые CSV → аномалии
    """

    # --- preprocess ---
    df_norm, scaler = preprocess_raw(df_pl)

    # Будем подавать в автоэнкодер нормированные признаки:
    X = df_norm[[f"{c}_norm" for c in num_cols]].values.astype("float32")
    region_ids = df_norm["region_id"].values.astype("int64")
    okved_ids = df_norm["okved_id"].values.astype("int64")

    # --- Прогон через модель ---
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

    # --- порог ---
    if threshold is None:
        threshold = np.percentile(errors, 99.5)

    is_anom = errors > threshold

    df_out = df_norm.copy()
    df_out["recon_error"] = errors
    df_out["is_anomaly"] = is_anom

    # --- Кластеризация только аномалий ---
    df_anom = df_out[df_out["is_anomaly"]].copy()

    if len(df_anom) > 5:
        latent_np = latent.cpu().numpy()[is_anom]

        tsne_2d = TSNE(n_components=2, perplexity=10).fit_transform(latent_np)
        clusterer = hdbscan.HDBSCAN(min_cluster_size=5)
        labels = clusterer.fit_predict(tsne_2d)

        df_anom["anomaly_cluster"] = labels
    else:
        df_anom["anomaly_cluster"] = -1

    return df_out, df_anom
files = ["/content/part_0.csv", "/content/part_1.csv"]

all_anoms = []

for f in files:
    print("=== Обрабатываю:", f)
    df_pl = pl.read_csv(f)
    df_full, df_anom = detect_anomalies_from_raw(df_pl, model)

    print("Аномалий:", df_anom.shape[0])
    all_anoms.append(df_anom)

# итог
import pandas as pd
result = pd.concat(all_anoms, ignore_index=True)
print("Всего аномалий:", result.shape[0])
result.head(10)
import os
import pickle
from pathlib import Path
import torch

# 1. Создаем папку artifacts/ если её ещё нет
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)

print("Saving artifacts to:", ARTIFACTS_DIR)

# 2. Сохраняем статистики нормализации (mean/std)
stats_path = ARTIFACTS_DIR / "stats_dict.pkl"
with open(stats_path, "wb") as f:
    pickle.dump(stats_dict, f)
print("Saved:", stats_path)

# 3. Сохраняем словари категорий
cats_path = ARTIFACTS_DIR / "categories.pkl"
with open(cats_path, "wb") as f:
    pickle.dump(
        {
            "region_categories": region_categories,
            "okved_categories": okved_categories,
        },
        f,
    )
print("Saved:", cats_path)

# 4. Сохраняем порог аномалии
threshold_path = ARTIFACTS_DIR / "threshold.txt"
with open(threshold_path, "w") as f:
    f.write(str(threshold))
print("Saved:", threshold_path)

# 5. Сохраняем веса модели
model_path = ARTIFACTS_DIR / "ae_with_embeddings.pt"
torch.save(model.state_dict(), model_path)
print("Saved:", model_path)

print("\nALL ARTIFACTS SAVED SUCCESSFULLY 🎉")
