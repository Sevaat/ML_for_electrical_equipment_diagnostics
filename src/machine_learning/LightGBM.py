import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, Any, Optional, Union, List
from pathlib import Path
import warnings

from machine_learning.base import TreeBasedForecaster

warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb


class LightGBMModel(TreeBasedForecaster):
    """
    Модель LightGBM для прогнозирования временных рядов.
    """

    def __init__(self, data: pd.DataFrame, target_col: str = 'oil_temperature',
                 date_col: str = 'timestamp', feature_cols: List[str] = None,
                 n_estimators: int = 100, max_depth: int = -1, learning_rate: float = 0.1,
                 num_leaves: int = 31, random_state: int = 42):
        """
        Инициализация LightGBM модели.

        Parameters
        ----------
        data : pd.DataFrame
            DataFrame с данными
        target_col : str
            Название целевой колонки
        date_col : str
            Название колонки с датой/временем
        feature_cols : List[str], optional
            Список признаков
        n_estimators : int
            Количество деревьев
        max_depth : int
            Максимальная глубина дерева (-1 для неограниченной)
        learning_rate : float
            Скорость обучения
        num_leaves : int
            Количество листьев в дереве
        random_state : int
            Seed для воспроизводимости
        """
        super().__init__(data, target_col, date_col, feature_cols)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.random_state = random_state
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1
        )

    def hyperparameter_tuning(self, X_train: np.ndarray, y_train: np.ndarray,
                              cv: int = 3) -> Dict[str, Any]:
        """
        Поиск оптимальных гиперпараметров с помощью GridSearchCV.

        Parameters
        ----------
        X_train : np.ndarray
            Обучающие признаки
        y_train : np.ndarray
            Обучающие цели
        cv : int
            Количество фолдов для кросс-валидации

        Returns
        -------
        Dict[str, Any]
            Лучшие параметры
        """
        print("🔍 Поиск оптимальных гиперпараметров LightGBM...")

        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [-1, 5, 10, 15],
            'learning_rate': [0.01, 0.05, 0.1, 0.3],
            'num_leaves': [15, 31, 63],
            'subsample': [0.8, 0.9, 1.0]
        }

        grid_search = GridSearchCV(
            self.model,
            param_grid,
            cv=cv,
            scoring='neg_mean_absolute_error',
            n_jobs=-1,
            verbose=0
        )

        grid_search.fit(X_train, y_train)

        print(f"✅ Лучшие параметры: {grid_search.best_params_}")
        print(f"   Лучший MAE: {-grid_search.best_score_:.4f}")

        self.model = grid_search.best_estimator_
        return grid_search.best_params_

    def fit(self, train_size: int = None, tune_hyperparams: bool = False,
            add_lags: bool = True, add_rolling: bool = True, add_time: bool = True):
        """
        Обучение LightGBM модели.

        Parameters
        ----------
        train_size : int, optional
            Размер обучающей выборки
        tune_hyperparams : bool
            Выполнять ли подбор гиперпараметров
        add_lags : bool
            Добавлять ли лаговые признаки
        add_rolling : bool
            Добавлять ли скользящие статистики
        add_time : bool
            Добавлять ли временные признаки
        """
        if train_size is None:
            train_size = len(self.data) - 24

        # Подготовка признаков
        X, y = self.prepare_features(self.data, add_lags, add_rolling, add_time)

        # Разделение на train/test
        X_train = X.iloc[:train_size]
        y_train = y.iloc[:train_size]

        print(f"\n📈 Обучение LightGBM модели...")
        print(f"   Размер обучающей выборки: {len(X_train)}")
        print(f"   Количество признаков: {X_train.shape[1]}")

        # Подбор гиперпараметров (опционально)
        if tune_hyperparams:
            self.hyperparameter_tuning(X_train, y_train)
        else:
            self.model.fit(X_train, y_train)

        # Сохраняем важность признаков
        self.feature_importance = dict(zip(X.columns, self.model.feature_importances_))

        # Сохраняем fitted values
        self.fitted_values = self.model.predict(X_train)
        self.train_size = train_size
        self.X_columns = X.columns

        print(f"✅ Модель LightGBM обучена")
        print(f"   R² на обучении: {self.model.score(X_train, y_train):.4f}")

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

        print(f"\n🔮 Прогноз на {steps} часов вперед...")

        # Подготовка признаков для прогноза
        X, y = self.prepare_features(self.data, add_lags=True, add_rolling=True, add_time=True)

        # Проверяем, что у нас достаточно данных
        if len(X) < steps:
            print(f"⚠️ Недостаточно данных для прогноза. Нужно {steps}, есть {len(X)}")
            steps = len(X)

        # Берем последние steps для прогноза
        X_test = X.iloc[-steps:]
        y_true = y.iloc[-steps:].values

        # Прогноз
        self.predictions = self.model.predict(X_test)

        # Анализ остатков (только если достаточно данных)
        if len(y_true) > 10:
            residuals = y_true - self.predictions
            self.plot_residuals_analysis(residuals)
        else:
            print(f"⚠️ Недостаточно данных для анализа остатков (n={len(y_true)})")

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

        # Подготовка данных для оценки
        X, y = self.prepare_features(self.data, add_lags=True, add_rolling=True, add_time=True)
        y_true = y.iloc[-test_size:].values

        metrics = self.evaluate(y_true, self.predictions[:test_size])

        print(f"\n📊 Оценка качества LightGBM модели:")
        for metric, value in metrics.items():
            print(f"   {metric}: {value:.4f}")

        # Визуализация прогноза
        self.plot_predictions(len(X) - test_size, test_size)

        # Визуализация важности признаков
        self.plot_feature_importance(top_n=15)

        return metrics
