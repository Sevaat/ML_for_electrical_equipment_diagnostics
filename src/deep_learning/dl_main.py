import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any

import torch

from src.deep_learning.LSTM import LSTMForecaster
from src.deep_learning.GRU import GRUForecaster
from src.deep_learning.Transformer import TransformerForecaster
from src.deep_learning.TFT import TemporalFusionTransformerForecaster
from src.deep_learning.Informer import InformerForecaster
from src.deep_learning.visualizations import DeepLearningVisualizer


def run_all_deep_learning_models(data_path: str) -> Dict[str, Any]:
    """
    Запуск всех deep learning моделей для прогнозирования температуры масла.

    Parameters
    ----------
    data_path : str
        Путь к CSV файлу с данными

    Returns
    -------
    Dict[str, Any]
        Результаты всех моделей
    """
    print("=" * 70)
    print("ПРОГНОЗИРОВАНИЕ ТЕМПЕРАТУРЫ МАСЛА (DEEP LEARNING МОДЕЛИ)")
    print("=" * 70)

    # Загрузка данных
    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    print(f"\n📊 Загружено {len(df)} записей")
    print(f"   Период: с {df['timestamp'].min()} по {df['timestamp'].max()}")

    # Общие параметры для всех моделей
    common_params = {
        'data': df,
        'target_col': 'oil_temperature',
        'date_col': 'timestamp',
        'feature_cols': ['high_fullload', 'high_lessload', 'middle_fullload',
                         'middle_lessload', 'low_fullload', 'low_lessload'],
        'seq_len': 96,  # 4 дня истории
        'pred_len': 24,  # прогноз на 24 часа
        'batch_size': 32,
        'epochs': 30,
        'learning_rate': 0.001,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    results = {}
    predictions = {}
    models = {}

    # 1. LSTM
    print("\n" + "=" * 60)
    print("1. LSTM (Long Short-Term Memory)")
    print("=" * 60)

    lstm = LSTMForecaster(
        **common_params,
        hidden_size=64,
        num_layers=2,
        dropout=0.1
    )
    lstm.fit()
    lstm.predict()
    results['LSTM'] = lstm.evaluate()
    predictions['LSTM'] = lstm.predictions
    models['LSTM'] = lstm
    lstm.plot_training_history()
    lstm.plot_predictions()

    # 2. GRU
    print("\n" + "=" * 60)
    print("2. GRU (Gated Recurrent Unit)")
    print("=" * 60)

    gru = GRUForecaster(
        **common_params,
        hidden_size=64,
        num_layers=2,
        dropout=0.1
    )
    gru.fit()
    gru.predict()
    results['GRU'] = gru.evaluate()
    predictions['GRU'] = gru.predictions
    models['GRU'] = gru
    gru.plot_training_history()
    gru.plot_predictions()

    # 3. Transformer
    print("\n" + "=" * 60)
    print("3. TRANSFORMER")
    print("=" * 60)

    transformer = TransformerForecaster(
        **common_params,
        d_model=64,
        nhead=4,
        num_encoder_layers=3,
        dim_feedforward=256,
        dropout=0.1
    )
    transformer.fit()
    transformer.predict()
    results['Transformer'] = transformer.evaluate()
    predictions['Transformer'] = transformer.predictions
    models['Transformer'] = transformer
    transformer.plot_training_history()
    transformer.plot_predictions()

    # 4. TFT (Temporal Fusion Transformer)
    print("\n" + "=" * 60)
    print("4. TFT (Temporal Fusion Transformer)")
    print("=" * 60)

    tft = TemporalFusionTransformerForecaster(
        **common_params,
        hidden_size=64,
        num_layers=2,
        dropout=0.1
    )
    tft.fit()
    tft.predict()
    results['TFT'] = tft.evaluate()
    predictions['TFT'] = tft.predictions
    models['TFT'] = tft
    tft.plot_training_history()
    tft.plot_predictions()

    # 5. Informer
    print("\n" + "=" * 60)
    print("5. INFORMER (с ProbSparse Attention)")
    print("=" * 60)

    informer = InformerForecaster(
        **common_params,
        d_model=128,
        n_heads=4,
        e_layers=2,
        d_ff=256,
        factor=3,
        dropout=0.05
    )

    informer.fit()
    informer.predict()
    results['Informer'] = informer.evaluate()
    predictions['Informer'] = informer.predictions
    models['Informer'] = informer
    informer.plot_training_history()
    informer.plot_predictions()

    # Сравнение моделей
    print("\n" + "=" * 60)
    print("СРАВНЕНИЕ ВСЕХ МОДЕЛЕЙ")
    print("=" * 60)

    comparison = pd.DataFrame(results).T
    print(comparison.round(6))

    # Визуализация сравнения
    actual = df['oil_temperature'].values[-24:]
    dates = df['timestamp'].values[-24:]

    DeepLearningVisualizer.plot_all_models_comparison(
        results, predictions, actual, dates
    )

    # Ошибки для box plot
    errors = {}
    for name, pred in predictions.items():
        errors[name] = np.abs(actual - pred[:24])

    DeepLearningVisualizer.plot_error_distribution(errors)

    # Вывод лучшей модели
    best_model = min(results.items(), key=lambda x: x[1]['MAE'])
    print(f"\n🏆 Лучшая модель: {best_model[0]} с MAE = {best_model[1]['MAE']:.6f}°C")

    return results, predictions, models


if __name__ == "__main__":
    filepath = Path(__file__).resolve().parent.parent.parent / "data" / "h1_train.csv"

    if filepath.exists():
        results, predictions, models = run_all_deep_learning_models(str(filepath))
    else:
        print(f"Файл не найден: {filepath}")