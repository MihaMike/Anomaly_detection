import torch
import torch.nn as nn
from torch.utils.data import Dataset


class AutoEncoder(nn.Module):
    """
    Простой автоэнкодер без лишних приколов.
    Это та самая "базовая модель", с которой обычно начинают.
    """
    def __init__(self, input_dim):
        super().__init__()
        # Кодировщик: постепенно ужимаем данные до латентного вектора размером 8.
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
        )
        # Декодировщик: пытаемся восстановить исходный вектор.
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
        )

    def forward(self, x):
        # Прогоняем данные через энкодер → получаем z → раскодируем обратно.
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat


class CompanyDataset(Dataset):
    """
    Кастомный датасет под нашу задачу.
    Тут три набора признаков:
      - числовые (нормализованные)
      - region_id (как индекс категории)
      - okved_id (тоже категория)
    Простой, но рабочий.
    """
    def __init__(self, X_num, region_ids, okved_ids):
        # Конвертим всё сразу в тензоры — чтоб не делать этого на каждой итерации.
        self.X_num = torch.tensor(X_num, dtype=torch.float32)
        self.region_ids = torch.tensor(region_ids, dtype=torch.long)
        self.okved_ids = torch.tensor(okved_ids, dtype=torch.long)

    def __len__(self):
        # Количество объектов — просто количество строк числовых данных.
        return self.X_num.shape[0]

    def __getitem__(self, idx):
        # Возвращаем всё, что нужно модели.
        return self.X_num[idx], self.region_ids[idx], self.okved_ids[idx]


class AEWithEmbeddings(nn.Module):
    """
    Улучшенная версия автоэнкодера:
    добавляем категориальные эмбеддинги для region и okved.

    То есть мы даём модели не тупые one-hot'ы,
    а компактные embeddings — как в NLP, только для категориек.
    """
    def __init__(self, num_input_dim, n_regions, n_okved,
                 emb_dim_region=4, emb_dim_okved=8):
        super().__init__()

        # Эмбеддинги категорий (каждый region_id и okved_id кодируются маленьким вектором)
        self.region_emb = nn.Embedding(n_regions, emb_dim_region)
        self.okved_emb = nn.Embedding(n_okved, emb_dim_okved)

        # Общий размер входа: числовые + все эмбеддинги
        total_in = num_input_dim + emb_dim_region + emb_dim_okved

        # Энкодер: ужимаем данные в компактный 16-dim латент
        self.encoder = nn.Sequential(
            nn.Linear(total_in, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
        )

        # Декодер: пытаемся реконструировать только числовые признаки
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, num_input_dim),
        )

    def forward(self, x_num, region_id, okved_id):
        # Достаём эмбеддинги для категориальных признаков
        reg_e = self.region_emb(region_id)      # (batch, emb_dim_region)
        okv_e = self.okved_emb(okved_id)        # (batch, emb_dim_okved)

        # Склеиваем всё в один длинный вектор
        x = torch.cat([x_num, reg_e, okv_e], dim=1)

        # Прогоняем через AE
        z = self.encoder(x)
        x_hat = self.decoder(z)

        return x_hat

