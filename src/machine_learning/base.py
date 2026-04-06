import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, Any, Optional, Union, List
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

# Настройка стиля графиков
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class TreeBasedForecaster:
    """
    Базовый класс для всех tree-based моделей прогнозирования временных рядов.
    """

    def __init__(self, data: pd.DataFrame, target_col: str = 'oil_temperature',
                 date_col: str = 'timestamp', feature_cols: List[str] = None):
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
        """
        self.data = data.copy()
        self.target_col = target_col
        self.date_col = date_col
        self.model = None
        self.scaler = StandardScaler()
        self.feature_importance = None
        self.predictions = None
        self.fitted_values = None

        # Убеждаемся, что даты в правильном формате
        if date_col in data.columns:
            self.data[date_col] = pd.to_datetime(self.data[date_col])
            self.data = self.data.sort_values(date_col).reset_index(drop=True)

        # Создаем признаки по умолчанию, если не указаны
        if feature_cols is None:
            self.feature_cols = [col for col in data.columns if col not in [target_col, date_col, 'item_id']]
        else:
            self.feature_cols = feature_cols

    def create_time_features(self, df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Создание временных признаков для модели.

        Parameters
        ----------
        df : pd.DataFrame, optional
            DataFrame для создания признаков

        Returns
        -------
        pd.DataFrame
            DataFrame с добавленными временными признаками
        """
        if df is None:
            df = self.data

        result_df = df.copy()

        # Базовые временные признаки
        result_df['hour'] = result_df[self.date_col].dt.hour
        result_df['day_of_week'] = result_df[self.date_col].dt.dayofweek
        result_df['month'] = result_df[self.date_col].dt.month
        result_df['day_of_year'] = result_df[self.date_col].dt.dayofyear
        result_df['week_of_year'] = result_df[self.date_col].dt.isocalendar().week.astype(int)
        result_df['is_weekend'] = (result_df['day_of_week'] >= 5).astype(int)

        # Циклические признаки для часов (sin/cos)
        result_df['hour_sin'] = np.sin(2 * np.pi * result_df['hour'] / 24)
        result_df['hour_cos'] = np.cos(2 * np.pi * result_df['hour'] / 24)

        # Циклические признаки для дня недели
        result_df['day_sin'] = np.sin(2 * np.pi * result_df['day_of_week'] / 7)
        result_df['day_cos'] = np.cos(2 * np.pi * result_df['day_of_week'] / 7)

        # Циклические признаки для месяца
        result_df['month_sin'] = np.sin(2 * np.pi * result_df['month'] / 12)
        result_df['month_cos'] = np.cos(2 * np.pi * result_df['month'] / 12)

        return result_df

    def create_lag_features(self, df: pd.DataFrame, lags: List[int] = [1, 2, 3, 6, 12, 24]) -> pd.DataFrame:
        """
        Создание лаговых признаков целевой переменной.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame с данными
        lags : List[int]
            Список лагов для создания

        Returns
        -------
        pd.DataFrame
            DataFrame с добавленными лаговыми признаками
        """
        result_df = df.copy()

        for lag in lags:
            result_df[f'target_lag_{lag}h'] = result_df[self.target_col].shift(lag)

        return result_df

    def create_rolling_features(self, df: pd.DataFrame, windows: List[int] = [3, 6, 12, 24]) -> pd.DataFrame:
        """
        Создание скользящих статистик для целевой переменной.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame с данными
        windows : List[int]
            Список окон для скользящих статистик

        Returns
        -------
        pd.DataFrame
            DataFrame с добавленными скользящими признаками
        """
        result_df = df.copy()

        for window in windows:
            result_df[f'target_rolling_mean_{window}h'] = result_df[self.target_col].rolling(window).mean()
            result_df[f'target_rolling_std_{window}h'] = result_df[self.target_col].rolling(window).std()
            result_df[f'target_rolling_min_{window}h'] = result_df[self.target_col].rolling(window).min()
            result_df[f'target_rolling_max_{window}h'] = result_df[self.target_col].rolling(window).max()

        return result_df

    def prepare_features(self, df: pd.DataFrame, add_lags: bool = True,
                         add_rolling: bool = True, add_time: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Подготовка признаков для обучения.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame с данными
        add_lags : bool
            Добавлять ли лаговые признаки
        add_rolling : bool
            Добавлять ли скользящие статистики
        add_time : bool
            Добавлять ли временные признаки

        Returns
        -------
        Tuple[pd.DataFrame, pd.Series]
            Признаки и целевая переменная
        """
        result_df = df.copy()

        # Добавляем временные признаки
        if add_time:
            result_df = self.create_time_features(result_df)

        # Добавляем лаговые признаки
        if add_lags:
            result_df = self.create_lag_features(result_df)

        # Добавляем скользящие статистики
        if add_rolling:
            result_df = self.create_rolling_features(result_df)

        # Удаляем строки с NaN
        result_df = result_df.dropna().reset_index(drop=True)

        # Определяем признаки
        feature_cols = self.feature_cols.copy()

        if add_time:
            time_features = ['hour', 'day_of_week', 'month', 'is_weekend',
                             'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'month_sin', 'month_cos']
            feature_cols.extend(time_features)

        if add_lags:
            lag_features = [f'target_lag_{lag}h' for lag in [1, 2, 3, 6, 12, 24]]
            feature_cols.extend(lag_features)

        if add_rolling:
            rolling_features = []
            for window in [3, 6, 12, 24]:
                rolling_features.extend([
                    f'target_rolling_mean_{window}h',
                    f'target_rolling_std_{window}h',
                    f'target_rolling_min_{window}h',
                    f'target_rolling_max_{window}h'
                ])
            feature_cols.extend(rolling_features)

        # Оставляем только существующие колонки
        existing_features = [col for col in feature_cols if col in result_df.columns]

        X = result_df[existing_features]
        y = result_df[self.target_col]

        return X, y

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
            'MAPE': mean_absolute_percentage_error(y_true, y_pred) * 100,
            'R2': r2_score(y_true, y_pred)
        }

    def plot_time_series(self, figsize: Tuple[int, int] = (15, 5)):
        """Визуализация временного ряда."""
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

    def plot_feature_importance(self, top_n: int = 20, figsize: Tuple[int, int] = (10, 8)):
        """
        Визуализация важности признаков.

        Parameters
        ----------
        top_n : int
            Количество топ признаков для отображения
        figsize : Tuple[int, int]
            Размер графика
        """
        if self.feature_importance is None:
            print("⚠️ Важность признаков не найдена. Модель не обучена или не поддерживает feature_importance.")
            return

        # Сортируем по важности
        importance_df = pd.DataFrame({
            'feature': list(self.feature_importance.keys()),
            'importance': list(self.feature_importance.values())
        }).sort_values('importance', ascending=False).head(top_n)

        fig, ax = plt.subplots(figsize=figsize)

        colors = plt.cm.viridis(np.linspace(0, 1, len(importance_df)))
        ax.barh(importance_df['feature'], importance_df['importance'], color=colors)

        ax.set_xlabel('Важность')
        ax.set_title(f'Топ-{top_n} важных признаков ({self.__class__.__name__})',
                     fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()
        plt.show()

    def plot_predictions(self, train_size: int, test_size: int, figsize: Tuple[int, int] = (15, 6)):
        """
        Визуализация прогнозов модели.

        Parameters
        ----------
        train_size : int
            Размер обучающей выборки
        test_size : int
            Размер тестовой выборки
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

        ax.plot(self.data[self.date_col][train_size:train_size + test_size],
                self.data[self.target_col][train_size:train_size + test_size],
                label='Actual', color='green', linewidth=1.5, alpha=0.8)

        # Прогноз
        forecast_dates = self.data[self.date_col][train_size:train_size + test_size]
        ax.plot(forecast_dates, self.predictions[:test_size],
                label='Forecast', color='red', linewidth=1.5, linestyle='--', marker='o', markersize=3)

        ax.set_title(f'Прогноз температуры масла ({self.__class__.__name__})',
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Дата')
        ax.set_ylabel('Температура масла (°C)')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_residuals_analysis(self, residuals: np.ndarray, figsize: Tuple[int, int] = (15, 10)):
        """
        Детальный анализ остатков модели.

        Parameters
        ----------
        residuals : np.ndarray
            Остатки модели
        figsize : Tuple[int, int]
            Размер графика
        """
        from scipy import stats
        from statsmodels.graphics.tsaplots import plot_acf

        fig, axes = plt.subplots(2, 2, figsize=figsize)

        # 1. Остатки во времени
        axes[0, 0].plot(residuals, color='blue', alpha=0.7)
        axes[0, 0].axhline(y=0, color='red', linestyle='--')
        axes[0, 0].set_title('Остатки во времени', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Время')
        axes[0, 0].set_ylabel('Остатки')
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Гистограмма остатков
        axes[0, 1].hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
        axes[0, 1].axvline(x=0, color='red', linestyle='--')
        axes[0, 1].set_title('Распределение остатков', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Остатки')
        axes[0, 1].set_ylabel('Частота')
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Q-Q plot
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q plot (нормальность остатков)', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)

        # 4. Автокорреляция остатков - ИСПРАВЛЕНАЯ ВЕРСИЯ
        # Проверяем длину остатков для определения количества лагов
        max_lags = min(40, len(residuals) // 2 - 1)
        if max_lags > 0:
            try:
                plot_acf(residuals, lags=max_lags, ax=axes[1, 1], alpha=0.05)
            except Exception as e:
                # Если не работает с alpha, пробуем без нее
                print(f"   Предупреждение: не удалось построить ACF с alpha, пробуем без нее: {e}")
                plot_acf(residuals, lags=max_lags, ax=axes[1, 1])
        else:
            axes[1, 1].text(0.5, 0.5, 'Недостаточно данных для ACF',
                            ha='center', va='center', transform=axes[1, 1].transAxes)

        axes[1, 1].set_title('Автокорреляция остатков', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        # Статистика остатков
        print(f"\n📊 Статистика остатков:")
        print(f"   Среднее: {np.mean(residuals):.4f}")
        print(f"   Стандартное отклонение: {np.std(residuals):.4f}")
        print(f"   Асимметрия: {stats.skew(residuals):.4f}")
        print(f"   Эксцесс: {stats.kurtosis(residuals):.4f}")