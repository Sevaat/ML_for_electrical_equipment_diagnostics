from src.classical_forecasting.base import TimeSeriesForecaster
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

class ARIMAModel(TimeSeriesForecaster):
    """
    Модель ARIMA (AutoRegressive Integrated Moving Average) для прогнозирования временных рядов.
    """

    def __init__(self, data: pd.DataFrame, target_col: str = 'oil_temperature',
                 date_col: str = 'timestamp'):
        """
        Инициализация ARIMA модели.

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
        self.order: Optional[Tuple[int, int, int]] = None
        self.seasonal_order: Optional[Tuple[int, int, int, int]] = None

    def find_best_params(self, train_data: np.ndarray,
                         p_range: range = range(0, 5),
                         d_range: range = range(0, 3),
                         q_range: range = range(0, 5)) -> Tuple[int, int, int]:
        """
        Поиск оптимальных параметров ARIMA по AIC.

        Parameters
        ----------
        train_data : np.ndarray
            Обучающие данные
        p_range, d_range, q_range : range
            Диапазоны параметров для поиска

        Returns
        -------
        Tuple[int, int, int]
            Оптимальные параметры (p, d, q)
        """
        best_aic = np.inf
        best_order = None

        print("🔍 Поиск оптимальных параметров ARIMA...")

        for p in p_range:
            for d in d_range:
                for q in q_range:
                    try:
                        model = ARIMA(train_data, order=(p, d, q))
                        fitted = model.fit()
                        aic = fitted.aic

                        if aic < best_aic:
                            best_aic = aic
                            best_order = (p, d, q)
                            print(f"   Новый лучший: order=({p},{d},{q}), AIC={aic:.2f}")
                    except:
                        continue

        print(f"✅ Оптимальные параметры: order={best_order}, AIC={best_aic:.2f}")
        self.order = best_order
        return best_order

    def check_stationarity(self, series: np.ndarray) -> bool:
        """
        Проверка стационарности ряда с помощью теста Дики-Фуллера.

        Parameters
        ----------
        series : np.ndarray
            Временной ряд для проверки

        Returns
        -------
        bool
            True если ряд стационарен
        """
        result = adfuller(series)
        print(f"\n📊 Тест Дики-Фуллера:")
        print(f"   Статистика: {result[0]:.4f}")
        print(f"   p-value: {result[1]:.4f}")
        print(f"   Критические значения:")
        for key, value in result[4].items():
            print(f"     {key}: {value:.4f}")

        is_stationary = result[1] < 0.05
        print(f"   Ряд {'стационарен' if is_stationary else 'не стационарен'}")
        return is_stationary

    def fit(self, train_size: int = None, order: Tuple[int, int, int] = None):
        """
        Обучение ARIMA модели.

        Parameters
        ----------
        train_size : int, optional
            Размер обучающей выборки (если None - используем все данные)
        order : Tuple[int, int, int], optional
            Параметры ARIMA (p, d, q)
        """
        if train_size is None:
            train_size = len(self.data) - 24  # Оставляем 24 часа для теста

        train_data = self.data[self.target_col].values[:train_size]

        # Проверяем стационарность
        self.check_stationarity(train_data)

        # Поиск параметров, если не указаны
        if order is None:
            self.find_best_params(train_data)
        else:
            self.order = order

        # Обучение модели
        print(f"\n📈 Обучение ARIMA модели с параметрами {self.order}...")
        self.model = ARIMA(train_data, order=self.order)
        self.fitted_model = self.model.fit()

        print(f"✅ Модель обучена")
        print(f"   AIC: {self.fitted_model.aic:.2f}")
        print(f"   BIC: {self.fitted_model.bic:.2f}")

        # Сохраняем fitted values
        self.fitted_values = self.fitted_model.fittedvalues
        self.train_size = train_size

        return self.fitted_model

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

        print(f"\n🔮 Прогноз на {steps} часов вперед...")
        forecast = self.fitted_model.forecast(steps=steps)

        # Исправление: если forecast уже numpy array, просто присваиваем
        if isinstance(forecast, np.ndarray):
            self.predictions = forecast
        else:
            self.predictions = forecast.values

        # Визуализация остатков
        residuals = self.fitted_model.resid
        self.plot_residuals(residuals)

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

        print(f"\n📊 Оценка качества ARIMA модели:")
        for metric, value in metrics.items():
            print(f"   {metric}: {value:.3f}")

        # Визуализация прогноза
        self.plot_predictions(self.train_size, test_size)

        return metrics