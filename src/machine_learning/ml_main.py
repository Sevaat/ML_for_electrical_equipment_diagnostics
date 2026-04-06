import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, Any, Optional, Union, List
from pathlib import Path
import warnings

from machine_learning.LightGBM import LightGBMModel
from machine_learning.RandomForest import RandomForestModel
from machine_learning.XGBoost import XGBoostModel
from machine_learning.base import TreeBasedForecaster

warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb


# Функция для запуска всех моделей
def run_tree_models_demo(data_path: str):
    """
    Запуск демонстрации всех tree-based моделей.

    Parameters
    ----------
    data_path : str
        Путь к CSV файлу с данными
    """
    print("=" * 60)
    print("ПРОГНОЗИРОВАНИЕ ТЕМПЕРАТУРЫ МАСЛА (TREE-BASED МОДЕЛИ)")
    print("=" * 60)

    # Загрузка данных
    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    print(f"\n📊 Загружено {len(df)} записей")
    print(f"   Период: с {df['timestamp'].min()} по {df['timestamp'].max()}")

    # Базовые признаки (исключаем временные, они будут созданы автоматически)
    feature_cols = ['high_fullload', 'high_lessload', 'middle_fullload',
                    'middle_lessload', 'low_fullload', 'low_lessload']

    # Словарь для хранения результатов
    results = {}
    models = {}

    # 1. Random Forest
    print("\n" + "=" * 60)
    print("1. RANDOM FOREST")
    print("=" * 60)

    rf_model = RandomForestModel(df, feature_cols=feature_cols, n_estimators=100, max_depth=10)
    rf_model.fit(train_size=len(df) - 24, tune_hyperparams=False)
    rf_model.predict(steps=24)
    results['Random Forest'] = rf_model.evaluate_forecast(test_size=24)
    models['Random Forest'] = rf_model

    # 2. XGBoost
    print("\n" + "=" * 60)
    print("2. XGBOOST")
    print("=" * 60)

    xgb_model = XGBoostModel(df, feature_cols=feature_cols, n_estimators=100, max_depth=6, learning_rate=0.1)
    xgb_model.fit(train_size=len(df) - 24, tune_hyperparams=False)
    xgb_model.predict(steps=24)
    results['XGBoost'] = xgb_model.evaluate_forecast(test_size=24)
    models['XGBoost'] = xgb_model

    # 3. LightGBM
    print("\n" + "=" * 60)
    print("3. LIGHTGBM")
    print("=" * 60)

    lgb_model = LightGBMModel(df, feature_cols=feature_cols, n_estimators=100, learning_rate=0.1)
    lgb_model.fit(train_size=len(df) - 24, tune_hyperparams=False)
    lgb_model.predict(steps=24)
    results['LightGBM'] = lgb_model.evaluate_forecast(test_size=24)
    models['LightGBM'] = lgb_model

    # Сравнение моделей
    print("\n" + "=" * 60)
    print("СРАВНЕНИЕ МОДЕЛЕЙ")
    print("=" * 60)

    comparison = pd.DataFrame(results).T
    print(comparison.round(4))

    # Визуализация сравнения
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # MAE сравнение
    axes[0].bar(comparison.index, comparison['MAE'], color=['green', 'orange', 'red'])
    axes[0].set_title('Средняя абсолютная ошибка (MAE)', fontweight='bold')
    axes[0].set_ylabel('MAE (°C)')
    axes[0].grid(True, alpha=0.3, axis='y')

    # RMSE сравнение
    axes[1].bar(comparison.index, comparison['RMSE'], color=['green', 'orange', 'red'])
    axes[1].set_title('Корень из среднеквадратичной ошибки (RMSE)', fontweight='bold')
    axes[1].set_ylabel('RMSE (°C)')
    axes[1].grid(True, alpha=0.3, axis='y')

    # R² сравнение
    axes[2].bar(comparison.index, comparison['R2'], color=['green', 'orange', 'red'])
    axes[2].set_title('Коэффициент детерминации (R²)', fontweight='bold')
    axes[2].set_ylabel('R²')
    axes[2].set_ylim(0, 1)
    axes[2].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.show()

    # Визуализация сравнения прогнозов
    fig, ax = plt.subplots(figsize=(15, 6))

    test_start = len(df) - 24
    test_dates = df['timestamp'].iloc[test_start:test_start + 24]
    actual = df['oil_temperature'].iloc[test_start:test_start + 24].values

    ax.plot(test_dates, actual, 'k-', linewidth=2, label='Actual', marker='o', markersize=4)

    for name, model in models.items():
        ax.plot(test_dates, model.predictions[:24], '--', linewidth=1.5, label=name, alpha=0.8)

    ax.set_title('Сравнение прогнозов tree-based моделей (24 часа)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Дата')
    ax.set_ylabel('Температура масла (°C)')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    return results, models


if __name__ == "__main__":
    # Путь к файлу
    filepath = Path(__file__).resolve().parent.parent.parent / "data" / "h1_train.csv"

    if filepath.exists():
        results, models = run_tree_models_demo(str(filepath))

        best_model = min(results.items(), key=lambda x: x[1]['MAE'])
        print(f"\n🏆 Лучшая модель: {best_model[0]} с MAE = {best_model[1]['MAE']:.4f}°C")
    else:
        print(f"Файл не найден: {filepath}")
