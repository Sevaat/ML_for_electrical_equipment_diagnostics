import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, Any, Optional, Union
from pathlib import Path
import warnings

from src.classical_forecasting.base import TimeSeriesForecaster

warnings.filterwarnings('ignore')

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error


class ProphetModel(TimeSeriesForecaster):
    """
    Модель Prophet от Facebook для прогнозирования временных рядов с сезонностью и праздниками.
    """

    def __init__(self, data: pd.DataFrame, target_col: str = 'oil_temperature',
                 date_col: str = 'timestamp'):
        """
        Инициализация Prophet модели.

        Parameters
        ----------
        data : pd.DataFrame
            DataFrame с данными
        target_col : str
            Название целевой колонки
        date_col : str
            Название колонки с датой/временем
        """
        super().__init__(data, target_col, date_col)
        self.model = None
        self.forecast = None

    def prepare_prophet_data(self) -> pd.DataFrame:
        """
        Подготовка данных для Prophet (нужны колонки ds и y).

        Returns
        -------
        pd.DataFrame
            DataFrame с колонками ds (дата) и y (значение)
        """
        prophet_df = pd.DataFrame({
            'ds': self.data[self.date_col],
            'y': self.data[self.target_col]
        })
        return prophet_df

    def fit(self, train_size: int = None,
            seasonality_mode: str = 'additive',
            yearly_seasonality: Union[bool, int] = True,
            weekly_seasonality: Union[bool, int] = True,
            daily_seasonality: Union[bool, int] = True,
            changepoint_prior_scale: float = 0.05):
        """
        Обучение Prophet модели.

        Parameters
        ----------
        train_size : int, optional
            Размер обучающей выборки
        seasonality_mode : str
            Режим сезонности ('additive' или 'multiplicative')
        yearly_seasonality : bool or int
            Годовая сезонность
        weekly_seasonality : bool or int
            Недельная сезонность
        daily_seasonality : bool or int
            Дневная сезонность
        changepoint_prior_scale : float
            Параметр гибкости тренда (чем больше, тем более гибкий тренд)
        """
        if train_size is None:
            train_size = len(self.data) - 24

        train_data = self.data.iloc[:train_size]
        prophet_df = self.prepare_prophet_data().iloc[:train_size]

        print(f"\n📈 Обучение Prophet модели...")
        print(f"   Размер обучающей выборки: {train_size} часов")
        print(f"   Сезонность: {seasonality_mode}")

        # Инициализация и обучение Prophet
        self.model = Prophet(
            seasonality_mode=seasonality_mode,
            yearly_seasonality=yearly_seasonality,
            weekly_seasonality=weekly_seasonality,
            daily_seasonality=daily_seasonality,
            changepoint_prior_scale=changepoint_prior_scale
        )

        self.model.fit(prophet_df)

        print(f"✅ Модель Prophet обучена")

        self.train_size = train_size
        self.fitted_values = self.model.predict(prophet_df)['yhat'].values

        return self.model

    def predict(self, steps: int = 24) -> np.ndarray:
        """
        Прогнозирование на заданное количество шагов.

        Parameters
        ----------
        steps : int
            Количество шагов прогноза (часов)

        Returns
        -------
        np.ndarray
            Прогнозные значения
        """
        if self.model is None:
            raise ValueError("Модель не обучена. Сначала вызовите fit()")

        print(f"\n🔮 Прогноз на {steps} часов вперед с помощью Prophet...")

        # Создаем DataFrame с будущими датами
        last_date = self.data[self.date_col].iloc[self.train_size - 1]
        future_dates = pd.date_range(start=last_date, periods=steps + 1, freq='h')[1:]

        future_df = pd.DataFrame({'ds': future_dates})

        # Прогноз
        self.forecast = self.model.predict(future_df)
        self.predictions = self.forecast['yhat'].values

        # Визуализация компонентов
        self.plot_components()

        return self.predictions

    def evaluate_forecast(self, test_size: int = 24) -> Dict[str, float]:
        """
        Оценка качества прогноза на тестовых данных.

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

        y_true = self.data[self.target_col].values[self.train_size:self.train_size + test_size]
        metrics = self.evaluate(y_true, self.predictions)

        print(f"\n📊 Оценка качества Prophet модели:")
        for metric, value in metrics.items():
            print(f"   {metric}: {value:.3f}")

        # Визуализация прогноза
        self.plot_predictions(self.train_size, test_size)

        # Дополнительная визуализация Prophet
        self.plot_forecast_components()

        return metrics

    def plot_components(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Визуализация компонентов Prophet модели (тренд, сезонности).

        Parameters
        ----------
        figsize : Tuple[int, int]
            Размер графика
        """
        if self.forecast is None:
            print("⚠️ Нет прогноза для визуализации компонентов.")
            return

        fig = self.model.plot_components(self.forecast, figsize=figsize)
        plt.suptitle('Компоненты Prophet модели', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

    def plot_forecast_components(self, figsize: Tuple[int, int] = (15, 6)):
        """
        Визуализация разложения прогноза на компоненты.

        Parameters
        ----------
        figsize : Tuple[int, int]
            Размер графика
        """
        if self.forecast is None:
            print("⚠️ Нет прогноза для визуализации.")
            return

        fig, ax = plt.subplots(figsize=figsize)

        # Тренд
        ax.plot(self.forecast['ds'], self.forecast['trend'],
                label='Тренд', linewidth=2, alpha=0.8)

        # Сезонность
        if 'yearly' in self.forecast.columns:
            ax.plot(self.forecast['ds'], self.forecast['yearly'],
                    label='Годовая сезонность', linewidth=1.5, alpha=0.7)
        if 'weekly' in self.forecast.columns:
            ax.plot(self.forecast['ds'], self.forecast['weekly'],
                    label='Недельная сезонность', linewidth=1.5, alpha=0.7)
        if 'daily' in self.forecast.columns:
            ax.plot(self.forecast['ds'], self.forecast['daily'],
                    label='Дневная сезонность', linewidth=1.5, alpha=0.7)

        # Общий прогноз
        ax.plot(self.forecast['ds'], self.forecast['yhat'],
                label='Общий прогноз', linewidth=2, color='red', linestyle='--')

        ax.set_title('Разложение прогноза на компоненты', fontsize=12, fontweight='bold')
        ax.set_xlabel('Дата')
        ax.set_ylabel('Значение')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()