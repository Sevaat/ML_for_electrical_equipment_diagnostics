import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Dict, Any, Optional, List, Union
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
import warnings

warnings.filterwarnings('ignore')

# Настройка стиля
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class TimeSeriesDataset(Dataset):
    """
    Датасет для временных рядов с sliding window подходом.
    """

    def __init__(self, data: np.ndarray, seq_len: int, pred_len: int):
        """
        Инициализация датасета.

        Parameters
        ----------
        data : np.ndarray
            Данные для создания окон
        seq_len : int
            Длина входной последовательности (encoder length)
        pred_len : int
            Длина прогноза (decoder length / prediction horizon)
        """
        self.data = torch.FloatTensor(data)
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self) -> int:
        """Количество доступных окон."""
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Получение пары (input, target).

        Parameters
        ----------
        idx : int
            Индекс окна

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            (входная последовательность, целевая последовательность)
        """
        x = self.data[idx:idx + self.seq_len]
        y = self.data[idx + self.seq_len:idx + self.seq_len + self.pred_len]
        return x, y


class BaseDeepLearningForecaster:
    """
    Базовый класс для всех deep learning моделей прогнозирования временных рядов.
    """

    def __init__(
            self,
            data: pd.DataFrame,
            target_col: str = 'oil_temperature',
            date_col: str = 'timestamp',
            feature_cols: Optional[List[str]] = None,
            seq_len: int = 96,
            pred_len: int = 24,
            batch_size: int = 32,
            epochs: int = 50,
            learning_rate: float = 0.001,
            device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Инициализация базового класса.

        Parameters
        ----------
        data : pd.DataFrame
            DataFrame с данными
        target_col : str
            Название целевой колонки
        date_col : str
            Название колонки с датой/временем
        feature_cols : List[str], optional
            Список признаков для обучения
        seq_len : int
            Длина входной последовательности (количество исторических часов)
        pred_len : int
            Длина прогноза (количество часов вперед)
        batch_size : int
            Размер батча для обучения
        epochs : int
            Количество эпох обучения
        learning_rate : float
            Скорость обучения
        device : str
            Устройство для обучения ('cuda' или 'cpu')
        """
        self.data = data.copy()
        self.target_col = target_col
        self.date_col = date_col
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.device = device

        # Подготовка признаков
        if feature_cols is None:
            self.feature_cols = [col for col in data.columns if col not in [target_col, date_col, 'item_id']]
        else:
            self.feature_cols = feature_cols

        # Масштабирование данных
        self.target_scaler = StandardScaler()
        self.feature_scaler = StandardScaler()

        self.model = None
        self.train_losses = []
        self.val_losses = []
        self.predictions = None
        self.fitted_values = None

        # Подготовка данных
        self._prepare_data()

        print(f"📊 Инициализация {self.__class__.__name__}")
        print(f"   Устройство: {self.device}")
        print(f"   Входная длина: {seq_len} часов")
        print(f"   Прогноз: {pred_len} часов")
        print(f"   Признаков: {len(self.feature_cols)}")

    def _create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Создание временных признаков."""
        result_df = df.copy()

        result_df['hour'] = result_df[self.date_col].dt.hour
        result_df['day_of_week'] = result_df[self.date_col].dt.dayofweek
        result_df['month'] = result_df[self.date_col].dt.month
        result_df['is_weekend'] = (result_df['day_of_week'] >= 5).astype(int)

        # Циклические признаки
        result_df['hour_sin'] = np.sin(2 * np.pi * result_df['hour'] / 24)
        result_df['hour_cos'] = np.cos(2 * np.pi * result_df['hour'] / 24)
        result_df['day_sin'] = np.sin(2 * np.pi * result_df['day_of_week'] / 7)
        result_df['day_cos'] = np.cos(2 * np.pi * result_df['day_of_week'] / 7)

        return result_df

    def _prepare_data(self):
        """Подготовка данных для обучения."""
        # Добавляем временные признаки
        data_with_features = self._create_time_features(self.data)

        # Масштабируем целевую переменную
        y = data_with_features[self.target_col].values.reshape(-1, 1)
        self.y_scaled = self.target_scaler.fit_transform(y).flatten()

        # Создаем sliding windows
        dataset = TimeSeriesDataset(self.y_scaled, self.seq_len, self.pred_len)

        # Разделяем на train/val (80/20)
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size

        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )

        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        self.val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        print(f"   Обучающих батчей: {len(self.train_loader)}")
        print(f"   Валидационных батчей: {len(self.val_loader)}")

    def _build_model(self) -> nn.Module:
        """
        Построение модели. Должен быть переопределен в дочерних классах.

        Returns
        -------
        nn.Module
            PyTorch модель
        """
        raise NotImplementedError("Дочерний класс должен реализовать _build_model()")

    def fit(self, verbose: bool = True) -> Dict[str, List[float]]:
        """
        Обучение модели.

        Parameters
        ----------
        verbose : bool
            Выводить ли прогресс обучения

        Returns
        -------
        Dict[str, List[float]]
            Словарь с историями потерь на train и val
        """
        self.model = self._build_model()
        self.model.to(self.device)

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

        self.train_losses = []
        self.val_losses = []

        print(f"\n🚀 Начало обучения {self.__class__.__name__}")

        for epoch in range(self.epochs):
            # Training
            self.model.train()
            train_loss = 0.0
            for batch_x, batch_y in self.train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

                # Добавляем размерность features (1)
                batch_x = batch_x.unsqueeze(-1)

                optimizer.zero_grad()
                output = self.model(batch_x)

                # output shape: (batch, seq_len) или (batch, pred_len)
                # В зависимости от модели, берем только pred_len
                if output.shape[1] > self.pred_len:
                    output = output[:, -self.pred_len:]
                elif output.shape[1] < self.pred_len:
                    # Если модель вернула меньше, чем нужно (не должно случиться)
                    output = torch.nn.functional.pad(output, (0, self.pred_len - output.shape[1]))

                loss = criterion(output, batch_y)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            train_loss /= len(self.train_loader)
            self.train_losses.append(train_loss)

            # Validation
            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y in self.val_loader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    batch_x = batch_x.unsqueeze(-1)
                    output = self.model(batch_x)

                    if output.shape[1] > self.pred_len:
                        output = output[:, -self.pred_len:]
                    elif output.shape[1] < self.pred_len:
                        output = torch.nn.functional.pad(output, (0, self.pred_len - output.shape[1]))

                    loss = criterion(output, batch_y)
                    val_loss += loss.item()

            val_loss /= len(self.val_loader)
            self.val_losses.append(val_loss)

            if verbose and (epoch + 1) % 10 == 0:
                print(f"   Epoch {epoch + 1}/{self.epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        print(f"✅ Обучение завершено")

        return {'train_loss': self.train_losses, 'val_loss': self.val_losses}

    def predict(self, steps: Optional[int] = None) -> np.ndarray:
        """
        Прогнозирование на заданное количество шагов.

        Parameters
        ----------
        steps : int, optional
            Количество шагов прогноза (если None, использует pred_len)

        Returns
        -------
        np.ndarray
            Прогнозные значения
        """
        if steps is None:
            steps = self.pred_len

        self.model.eval()

        # Берем последние seq_len значений для прогноза
        last_sequence = self.y_scaled[-self.seq_len:]
        input_tensor = torch.FloatTensor(last_sequence).unsqueeze(0).unsqueeze(-1).to(self.device)

        predictions_scaled = []

        with torch.no_grad():
            # Получаем прогноз от модели
            output = self.model(input_tensor)

            # Если модель вернула последовательность, берем нужную часть
            if output.shape[1] >= steps:
                predictions_scaled = output[0, :steps].cpu().numpy()
            else:
                # Иначе генерируем итеративно
                current_input = input_tensor
                for _ in range(steps):
                    output = self.model(current_input)
                    next_pred = output[0, -1, 0] if output.dim() > 2 else output[0, -1]
                    predictions_scaled.append(next_pred.item())

                    # Обновляем вход
                    new_input = torch.cat([current_input[0, 1:, 0], next_pred.unsqueeze(0)])
                    current_input = new_input.unsqueeze(0).unsqueeze(-1)

                predictions_scaled = np.array(predictions_scaled)

        # Обратное масштабирование
        self.predictions = self.target_scaler.inverse_transform(
            np.array(predictions_scaled).reshape(-1, 1)
        ).flatten()

        return self.predictions

    def evaluate(self, test_size: int = 24) -> Dict[str, float]:
        """
        Оценка качества прогноза.

        Parameters
        ----------
        test_size : int
            Размер тестовой выборки

        Returns
        -------
        Dict[str, float]
            Метрики качества
        """
        if self.predictions is None:
            self.predict(test_size)

        # Фактические значения
        y_true = self.data[self.target_col].values[-test_size:]

        metrics = {
            'MAE': mean_absolute_error(y_true, self.predictions[:test_size]),
            'RMSE': np.sqrt(mean_squared_error(y_true, self.predictions[:test_size])),
            'MAPE': mean_absolute_percentage_error(y_true, self.predictions[:test_size]) * 100,
            'R2': r2_score(y_true, self.predictions[:test_size])
        }

        print(f"\n📊 Оценка качества {self.__class__.__name__}:")
        for metric, value in metrics.items():
            print(f"   {metric}: {value:.4f}")

        return metrics

    def plot_training_history(self, figsize: Tuple[int, int] = (12, 5)):
        """Визуализация истории обучения."""
        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(self.train_losses, label='Train Loss', linewidth=1.5)
        ax.plot(self.val_losses, label='Validation Loss', linewidth=1.5)
        ax.set_title(f'История обучения ({self.__class__.__name__})', fontsize=14, fontweight='bold')
        ax.set_xlabel('Эпоха')
        ax.set_ylabel('Loss (MSE)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_predictions(self, test_size: int = 24, figsize: Tuple[int, int] = (15, 6)):
        """Визуализация прогнозов."""
        if self.predictions is None:
            self.predict(test_size)

        fig, ax = plt.subplots(figsize=figsize)

        # Фактические значения
        dates = self.data[self.date_col].values
        actual = self.data[self.target_col].values

        ax.plot(dates[-test_size - 100:-test_size], actual[-test_size - 100:-test_size],
                'b-', label='Исторические данные', linewidth=1, alpha=0.7)
        ax.plot(dates[-test_size:], actual[-test_size:],
                'g-', label='Фактические', linewidth=2, marker='o', markersize=4)
        ax.plot(dates[-test_size:], self.predictions[:test_size],
                'r--', label='Прогноз', linewidth=2, marker='s', markersize=4)

        ax.set_title(f'Прогноз температуры масла ({self.__class__.__name__})',
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Дата')
        ax.set_ylabel('Температура масла (°C)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def save_model(self, path: str):
        """Сохранение модели."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'target_scaler': self.target_scaler,
            'feature_scaler': self.feature_scaler,
            'seq_len': self.seq_len,
            'pred_len': self.pred_len,
            'feature_cols': self.feature_cols
        }, path)
        print(f"✅ Модель сохранена в {path}")

    def load_model(self, path: str):
        """Загрузка модели."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model = self._build_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.target_scaler = checkpoint['target_scaler']
        self.feature_scaler = checkpoint['feature_scaler']
        self.seq_len = checkpoint['seq_len']
        self.pred_len = checkpoint['pred_len']
        self.feature_cols = checkpoint['feature_cols']
        print(f"✅ Модель загружена из {path}")