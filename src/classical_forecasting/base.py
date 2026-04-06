import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, Any, Optional, Union
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

# Настройка стиля графиков
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class TimeSeriesForecaster:
    """
    Базовый класс для всех моделей прогнозирования временных рядов.
    Содержит общие методы для визуализации и оценки качества.
    """

    def __init__(self, data: pd.DataFrame, target_col: str = 'oil_temperature',
                 date_col: str = 'timestamp'):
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
        """
        self.data = data.copy()
        self.target_col = target_col
        self.date_col = date_col
        self.model = None
        self.predictions = None
        self.fitted_values = None

        # Убеждаемся, что даты в правильном формате
        if date_col in data.columns:
            self.data[date_col] = pd.to_datetime(self.data[date_col])
            self.data = self.data.sort_values(date_col).reset_index(drop=True)

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Оценка качества прогноза.

        Parameters
        ----------
        y_true : np.ndarray
            Фактические значения
        y_pred : np.ndarray
            Прогнозные значения

        Returns
        -------
        Dict[str, float]
            Словарь с метриками качества
        """
        return {
            'MAE': mean_absolute_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAPE': mean_absolute_percentage_error(y_true, y_pred) * 100
        }

    def plot_time_series(self, figsize: Tuple[int, int] = (15, 5)):
        """
        Визуализация временного ряда.

        Parameters
        ----------
        figsize : Tuple[int, int]
            Размер графика
        """
        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(self.data[self.date_col], self.data[self.target_col],
                linewidth=1, color='blue', alpha=0.7)
        ax.set_title(f'Временной ряд: {self.target_col}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Дата')
        ax.set_ylabel('Температура масла (°C)')
        ax.grid(True, alpha=0.3)

        # Добавляем статистику
        stats_text = f"Mean: {self.data[self.target_col].mean():.1f}°C\n"
        stats_text += f"Std: {self.data[self.target_col].std():.1f}°C\n"
        stats_text += f"Min: {self.data[self.target_col].min():.1f}°C\n"
        stats_text += f"Max: {self.data[self.target_col].max():.1f}°C"

        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.show()

    def plot_distribution(self, figsize: Tuple[int, int] = (12, 4)):
        """
        Визуализация распределения целевой переменной.

        Parameters
        ----------
        figsize : Tuple[int, int]
            Размер графика
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # Гистограмма
        ax1.hist(self.data[self.target_col], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
        ax1.axvline(self.data[self.target_col].mean(), color='red', linestyle='--',
                    label=f'Mean: {self.data[self.target_col].mean():.1f}°C')
        ax1.axvline(self.data[self.target_col].median(), color='green', linestyle='--',
                    label=f'Median: {self.data[self.target_col].median():.1f}°C')
        ax1.set_title('Распределение температуры масла')
        ax1.set_xlabel('Температура (°C)')
        ax1.set_ylabel('Частота')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Box plot
        box_data = [self.data[self.target_col]]
        bp = ax2.boxplot(box_data, vert=True, patch_artist=True)
        bp['boxes'][0].set_facecolor('lightblue')
        ax2.set_title('Box Plot температуры масла')
        ax2.set_ylabel('Температура (°C)')
        ax2.set_xticklabels(['Oil Temperature'])
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_acf_pacf(self, lags: int = 40, figsize: Tuple[int, int] = (12, 8)):
        """
        Визуализация автокорреляционной и частичной автокорреляционной функций.

        Parameters
        ----------
        lags : int
            Количество лагов для отображения
        figsize : Tuple[int, int]
            Размер графика
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)

        plot_acf(self.data[self.target_col], lags=lags, ax=ax1, alpha=0.05)
        ax1.set_title('Автокорреляционная функция (ACF)', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Лаг')
        ax1.set_ylabel('Корреляция')
        ax1.grid(True, alpha=0.3)

        plot_pacf(self.data[self.target_col], lags=lags, ax=ax2, alpha=0.05, method='ywm')
        ax2.set_title('Частичная автокорреляционная функция (PACF)', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Лаг')
        ax2.set_ylabel('Корреляция')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_predictions(self, train_size: int, forecast_steps: int,
                         figsize: Tuple[int, int] = (15, 6)):
        """
        Визуализация прогнозов модели.

        Parameters
        ----------
        train_size : int
            Размер обучающей выборки
        forecast_steps : int
            Количество шагов прогноза
        figsize : Tuple[int, int]
            Размер графика
        """
        if self.predictions is None:
            print("⚠️ Нет прогнозов для визуализации. Сначала обучите модель и сделайте прогноз.")
            return

        fig, ax = plt.subplots(figsize=figsize)

        # Исторические данные
        ax.plot(self.data[self.date_col][:train_size],
                self.data[self.target_col][:train_size],
                label='Train', color='blue', linewidth=1, alpha=0.7)

        ax.plot(self.data[self.date_col][train_size:train_size + forecast_steps],
                self.data[self.target_col][train_size:train_size + forecast_steps],
                label='Actual', color='green', linewidth=1.5, alpha=0.8)

        # Прогноз
        forecast_dates = self.data[self.date_col][train_size:train_size + forecast_steps]
        ax.plot(forecast_dates, self.predictions,
                label='Forecast', color='red', linewidth=1.5, linestyle='--', marker='o', markersize=3)

        ax.set_title(f'Прогноз температуры масла ({self.__class__.__name__})',
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Дата')
        ax.set_ylabel('Температура масла (°C)')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_residuals(self, residuals: np.ndarray, figsize: Tuple[int, int] = (12, 5)):
        """
        Визуализация остатков модели.

        Parameters
        ----------
        residuals : np.ndarray
            Остатки модели
        figsize : Tuple[int, int]
            Размер графика
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # Остатки во времени
        ax1.plot(residuals, color='blue', alpha=0.7)
        ax1.axhline(y=0, color='red', linestyle='--')
        ax1.set_title('Остатки модели', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Время')
        ax1.set_ylabel('Остатки')
        ax1.grid(True, alpha=0.3)

        # Гистограмма остатков
        ax2.hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
        ax2.set_title('Распределение остатков', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Остатки')
        ax2.set_ylabel('Частота')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()