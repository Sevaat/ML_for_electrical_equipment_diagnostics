import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import warnings

from src.classical_forecasting.ARIMA import ARIMAModel
from src.classical_forecasting.Prothet import ProphetModel
from src.classical_forecasting.SARIMA import SARIMAModel
from src.classical_forecasting.base import TimeSeriesForecaster

warnings.filterwarnings('ignore')


# Пример использования всех моделей
def run_forecasting_demo(data_path: str):
    """Запуск всех моделей прогнозирования."""
    print("=" * 60)
    print("ПРОГНОЗИРОВАНИЕ ТЕМПЕРАТУРЫ МАСЛА ТРАНСФОРМАТОРА")
    print("=" * 60)

    # Загрузка данных
    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    print(f"\n📊 Загружено {len(df)} записей")
    print(f"   Период: с {df['timestamp'].min()} по {df['timestamp'].max()}")

    # Визуализация
    forecaster_base = TimeSeriesForecaster(df)
    forecaster_base.plot_time_series()
    forecaster_base.plot_distribution()

    # ARIMA
    print("\n" + "=" * 60)
    print("1. МОДЕЛЬ ARIMA")
    print("=" * 60)

    arima_model = ARIMAModel(df)
    arima_model.fit(train_size=len(df) - 24)
    arima_model.predict(steps=24)
    arima_metrics = arima_model.evaluate_forecast(test_size=24)

    # SARIMA
    print("\n" + "=" * 60)
    print("2. МОДЕЛЬ SARIMA (с учетом суточной сезонности)")
    print("=" * 60)

    sarima_model = SARIMAModel(df, seasonal_period=24)
    sarima_model.fit(train_size=len(df) - 24)
    sarima_model.predict(steps=24)
    sarima_metrics = sarima_model.evaluate_forecast(test_size=24)

    # Prophet
    print("\n" + "=" * 60)
    print("3. МОДЕЛЬ PROPHET")
    print("=" * 60)

    prophet_model = ProphetModel(df)
    prophet_model.fit(train_size=len(df) - 24)
    prophet_model.predict(steps=24)
    prophet_metrics = prophet_model.evaluate_forecast(test_size=24)

    # Сравнение моделей
    print("\n" + "=" * 60)
    print("СРАВНЕНИЕ МОДЕЛЕЙ")
    print("=" * 60)

    comparison = pd.DataFrame({
        'ARIMA': arima_metrics,
        'SARIMA': sarima_metrics,
        'Prophet': prophet_metrics
    }).T

    print(comparison)

    # Визуализация сравнения
    fig, ax = plt.subplots(figsize=(10, 6))
    comparison[['MAE', 'RMSE']].plot(kind='bar', ax=ax)
    ax.set_title('Сравнение качества моделей прогнозирования')
    ax.set_ylabel('Ошибка')
    ax.set_xlabel('Модель')
    ax.legend(title='Метрика')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    return comparison


def compare_forecasts_visually(data_path: str):
    """Визуальное сравнение прогнозов всех трех моделей"""

    # Загрузка данных
    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Обучение и прогноз всех моделей
    models = {
        'ARIMA (4,1,2)': ARIMAModel(df),
        'SARIMA (1,1,2)(1,1,1,24)': SARIMAModel(df, seasonal_period=24),
        'Prophet': ProphetModel(df)
    }

    forecasts = {}
    metrics_dict = {}

    for name, model in models.items():
        print(f"\n📊 Обучаем {name}...")

        if name == 'ARIMA (4,1,2)':
            model.fit(train_size=len(df) - 24, order=(4, 1, 2))
        elif name == 'SARIMA (1,1,2)(1,1,1,24)':
            model.fit(train_size=len(df) - 24, order=(1, 1, 2), seasonal_order=(1, 1, 1, 24))
        else:
            model.fit(train_size=len(df) - 24)

        pred = model.predict(steps=24)
        forecasts[name] = pred
        metrics_dict[name] = model.evaluate_forecast(test_size=24)

    # Визуализация сравнения прогнозов
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. Сравнение прогнозов
    ax1 = axes[0, 0]
    test_start = len(df) - 24
    test_dates = df['timestamp'].iloc[test_start:test_start + 24]
    actual = df['oil_temperature'].iloc[test_start:test_start + 24].values

    ax1.plot(test_dates, actual, 'k-', linewidth=2, label='Actual', marker='o', markersize=4)
    for name, pred in forecasts.items():
        ax1.plot(test_dates, pred[:24], '--', linewidth=1.5, label=name, alpha=0.8)

    ax1.set_title('Сравнение прогнозов всех моделей (24 часа)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Дата')
    ax1.set_ylabel('Температура масла (°C)')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)

    # 2. Ошибки моделей (MAE)
    ax2 = axes[0, 1]
    models_names = list(metrics_dict.keys())
    mae_values = [metrics_dict[m]['MAE'] for m in models_names]
    colors = ['green', 'orange', 'red']

    bars = ax2.bar(models_names, mae_values, color=colors, edgecolor='black')
    ax2.set_title('Средняя абсолютная ошибка (MAE)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('MAE (°C)')
    ax2.set_ylim(0, max(mae_values) * 1.2)

    # Добавляем значения на столбцы
    for bar, val in zip(bars, mae_values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')

    # 3. Относительные ошибки (MAPE)
    ax3 = axes[1, 0]
    mape_values = [metrics_dict[m]['MAPE'] for m in models_names]

    bars = ax3.bar(models_names, mape_values, color=colors, edgecolor='black')
    ax3.set_title('Относительная ошибка (MAPE)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('MAPE (%)')
    ax3.set_ylim(0, max(mape_values) * 1.2)

    for bar, val in zip(bars, mape_values):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                 f'{val:.2f}%', ha='center', va='bottom', fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')

    # 4. Корреляция прогнозов с фактическими значениями
    ax4 = axes[1, 1]

    for name, pred in forecasts.items():
        ax4.scatter(actual, pred[:24], alpha=0.7, label=name, s=50)

    # Линия идеального прогноза
    min_val = min(actual.min(), min(p[:24].min() for p in forecasts.values()))
    max_val = max(actual.max(), max(p[:24].max() for p in forecasts.values()))
    ax4.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='Идеальный прогноз')

    ax4.set_title('Прогноз vs Факт', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Фактическая температура (°C)')
    ax4.set_ylabel('Прогнозируемая температура (°C)')
    ax4.legend(loc='best')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    return metrics_dict, forecasts

if __name__ == "__main__":
    filepath = Path(__file__).resolve().parent.parent.parent / "data" / "h1_train.csv"
    if filepath.exists():
        results = run_forecasting_demo(str(filepath))

        metrics, forecasts = compare_forecasts_visually(str(filepath))
    else:
        print(f"Файл не найден: {filepath}")
