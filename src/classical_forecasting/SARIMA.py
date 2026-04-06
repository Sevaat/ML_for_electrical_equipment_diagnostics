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


class SARIMAModel(TimeSeriesForecaster):
    """
    Модель SARIMA (Seasonal ARIMA) для прогнозирования временных рядов с сезонностью.
    """

    def __init__(self, data: pd.DataFrame, target_col: str = 'oil_temperature',
                 date_col: str = 'timestamp', seasonal_period: int = 24):
        """
        Инициализация SARIMA модели.

        Parameters
        ----------
        data : pd.DataFrame
            DataFrame с данными
        target_col : str
            Название целевой колонки
        date_col : str
            Название колонки с датой/временем
        seasonal_period : int
            Период сезонности (по умолчанию 24 часа - суточная сезонность)
        """
        super().__init__(data, target_col, date_col)
        self.seasonal_period = seasonal_period
        self.order: Optional[Tuple[int, int, int]] = None
        self.seasonal_order: Optional[Tuple[int, int, int, int]] = None

    def find_best_params(self, train_data: np.ndarray,
                         p_range: range = range(0, 3),
                         d_range: range = range(0, 2),
                         q_range: range = range(0, 3),
                         P_range: range = range(0, 2),
                         D_range: range = range(0, 2),
                         Q_range: range = range(0, 2)) -> Tuple[Tuple[int, int, int], Tuple[int, int, int, int]]:
        """
        Поиск оптимальных параметров SARIMA по AIC.

        Parameters
        ----------
        train_data : np.ndarray
            Обучающие данные
        p_range, d_range, q_range : range
            Диапазоны несезонных параметров
        P_range, D_range, Q_range : range
            Диапазоны сезонных параметров

        Returns
        -------
        Tuple[Tuple[int, int, int], Tuple[int, int, int, int]]
            Оптимальные параметры (order, seasonal_order)
        """
        best_aic = np.inf
        best_order = None
        best_seasonal_order = None

        print("🔍 Поиск оптимальных параметров SARIMA (может занять некоторое время)...")

        for p in p_range:
            for d in d_range:
                for q in q_range:
                    for P in P_range:
                        for D in D_range:
                            for Q in Q_range:
                                try:
                                    model = SARIMAX(train_data,
                                                    order=(p, d, q),
                                                    seasonal_order=(P, D, Q, self.seasonal_period))
                                    fitted = model.fit(disp=False)
                                    aic = fitted.aic

                                    if aic < best_aic:
                                        best_aic = aic
                                        best_order = (p, d, q)
                                        best_seasonal_order = (P, D, Q, self.seasonal_period)
                                        print(
                                            f"   Новый лучший: order={best_order}, seasonal={best_seasonal_order}, AIC={aic:.2f}")
                                except:
                                    continue

        print(f"✅ Оптимальные параметры:")
        print(f"   order={best_order}")
        print(f"   seasonal_order={best_seasonal_order}")
        print(f"   AIC={best_aic:.2f}")

        self.order = best_order
        self.seasonal_order = best_seasonal_order
        return best_order, best_seasonal_order

    def fit(self, train_size: int = None,
            order: Tuple[int, int, int] = None,
            seasonal_order: Tuple[int, int, int, int] = None):
        """
        Обучение SARIMA модели.

        Parameters
        ----------
        train_size : int, optional
            Размер обучающей выборки
        order : Tuple[int, int, int], optional
            Несезонные параметры (p, d, q)
        seasonal_order : Tuple[int, int, int, int], optional
            Сезонные параметры (P, D, Q, S)
        """
        if train_size is None:
            train_size = len(self.data) - 24

        train_data = self.data[self.target_col].values[:train_size]

        # Поиск параметров, если не указаны
        if order is None or seasonal_order is None:
            self.find_best_params(train_data)
        else:
            self.order = order
            self.seasonal_order = seasonal_order

        # Обучение модели
        print(f"\n📈 Обучение SARIMA модели...")
        print(f"   order={self.order}")
        print(f"   seasonal_order={self.seasonal_order}")

        self.model = SARIMAX(train_data,
                             order=self.order,
                             seasonal_order=self.seasonal_order)
        self.fitted_model = self.model.fit(disp=False)

        print(f"✅ Модель обучена")
        print(f"   AIC: {self.fitted_model.aic:.2f}")
        print(f"   BIC: {self.fitted_model.bic:.2f}")

        self.fitted_values = self.fitted_model.fittedvalues
        self.train_size = train_size

        return self.fitted_model

    def predict(self, steps: int = 24) -> np.ndarray:
        """
        Прогнозирование на заданное количество шагов.

        Parameters
        ----------
        steps : int
            Количество шагов прогноза

        Returns
        -------
        np.ndarray
            Прогнозные значения
        """
        if self.model is None:
            raise ValueError("Модель не обучена. Сначала вызовите fit()")

        print(f"\n🔮 Прогноз на {steps} часов вперед с учетом сезонности...")
        forecast = self.fitted_model.forecast(steps=steps)

        # Исправление: проверяем тип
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

        print(f"\n📊 Оценка качества SARIMA модели:")
        for metric, value in metrics.items():
            print(f"   {metric}: {value:.3f}")

        # Визуализация прогноза
        self.plot_predictions(self.train_size, test_size)

        return metrics

    def decompose_seasonal(self, figsize: Tuple[int, int] = (15, 10)):
        """
        Декомпозиция временного ряда на тренд, сезонность и остатки.

        Parameters
        ----------
        figsize : Tuple[int, int]
            Размер графика
        """
        from statsmodels.tsa.seasonal import seasonal_decompose

        decomposition = seasonal_decompose(self.data[self.target_col].values,
                                           model='additive',
                                           period=self.seasonal_period)

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(4, 1, figsize=figsize)

        ax1.plot(self.data[self.date_col], decomposition.observed)
        ax1.set_title('Наблюдаемый ряд', fontweight='bold')
        ax1.set_ylabel('Температура')

        ax2.plot(self.data[self.date_col], decomposition.trend)
        ax2.set_title('Тренд', fontweight='bold')
        ax2.set_ylabel('Температура')

        ax3.plot(self.data[self.date_col], decomposition.seasonal)
        ax3.set_title(f'Сезонность (период = {self.seasonal_period} часа)', fontweight='bold')
        ax3.set_ylabel('Сезонная компонента')

        ax4.plot(self.data[self.date_col], decomposition.resid)
        ax4.set_title('Остатки', fontweight='bold')
        ax4.set_ylabel('Остатки')
        ax4.set_xlabel('Дата')

        plt.tight_layout()
        plt.show()