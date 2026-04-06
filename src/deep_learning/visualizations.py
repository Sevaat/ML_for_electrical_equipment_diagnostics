import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional


class DeepLearningVisualizer:
    """
    Класс для визуализации результатов deep learning моделей.
    """

    @staticmethod
    def plot_all_models_comparison(
            results: Dict[str, Dict[str, float]],
            predictions: Dict[str, np.ndarray],
            actual: np.ndarray,
            dates: pd.DatetimeIndex,
            figsize: Tuple[int, int] = (18, 12)
    ):
        """
        Сравнение всех моделей на одном графике.

        Parameters
        ----------
        results : Dict[str, Dict[str, float]]
            Словарь с метриками для каждой модели
        predictions : Dict[str, np.ndarray]
            Словарь с прогнозами для каждой модели
        actual : np.ndarray
            Фактические значения
        dates : pd.DatetimeIndex
            Даты для оси X
        figsize : Tuple[int, int]
            Размер графика
        """
        fig = plt.figure(figsize=figsize)

        # 1. Сравнение прогнозов
        ax1 = plt.subplot(2, 2, 1)
        ax1.plot(dates, actual, 'k-', linewidth=2, label='Actual', marker='o', markersize=4)

        colors = ['blue', 'red', 'green', 'purple', 'orange']
        for (name, pred), color in zip(predictions.items(), colors):
            ax1.plot(dates, pred[:len(actual)], '--', linewidth=1.5, label=name, color=color, alpha=0.8)

        ax1.set_title('Сравнение прогнозов всех моделей', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Дата')
        ax1.set_ylabel('Температура масла (°C)')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)

        # 2. Сравнение MAE
        ax2 = plt.subplot(2, 2, 2)
        models = list(results.keys())
        mae_values = [results[m]['MAE'] for m in models]

        bars = ax2.bar(models, mae_values, color=['blue', 'red', 'green', 'purple', 'orange'])
        ax2.set_title('Средняя абсолютная ошибка (MAE)', fontsize=14, fontweight='bold')
        ax2.set_ylabel('MAE (°C)')
        ax2.set_ylim(0, max(mae_values) * 1.2)

        for bar, val in zip(bars, mae_values):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')

        # 3. Сравнение RMSE
        ax3 = plt.subplot(2, 2, 3)
        rmse_values = [results[m]['RMSE'] for m in models]

        bars = ax3.bar(models, rmse_values, color=['blue', 'red', 'green', 'purple', 'orange'])
        ax3.set_title('Корень из среднеквадратичной ошибки (RMSE)', fontsize=14, fontweight='bold')
        ax3.set_ylabel('RMSE (°C)')
        ax3.set_ylim(0, max(rmse_values) * 1.2)

        for bar, val in zip(bars, rmse_values):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y')

        # 4. Сравнение R²
        ax4 = plt.subplot(2, 2, 4)
        r2_values = [results[m]['R2'] for m in models]

        bars = ax4.bar(models, r2_values, color=['blue', 'red', 'green', 'purple', 'orange'])
        ax4.set_title('Коэффициент детерминации (R²)', fontsize=14, fontweight='bold')
        ax4.set_ylabel('R²')
        ax4.set_ylim(0, 1)

        for bar, val in zip(bars, r2_values):
            ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_error_distribution(
            errors: Dict[str, np.ndarray],
            figsize: Tuple[int, int] = (12, 6)
    ):
        """
        Визуализация распределения ошибок для каждой модели.

        Parameters
        ----------
        errors : Dict[str, np.ndarray]
            Словарь с ошибками для каждой модели
        figsize : Tuple[int, int]
            Размер графика
        """
        fig, ax = plt.subplots(figsize=figsize)

        # Box plot
        data = [errors[name] for name in errors.keys()]
        labels = list(errors.keys())

        bp = ax.boxplot(data, labels=labels, patch_artist=True)

        # Цвета для boxplot
        colors = ['lightblue', 'lightcoral', 'lightgreen', 'plum', 'orange']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)

        ax.set_title('Распределение абсолютных ошибок моделей', fontsize=14, fontweight='bold')
        ax.set_xlabel('Модель')
        ax.set_ylabel('Абсолютная ошибка (°C)')
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.show()