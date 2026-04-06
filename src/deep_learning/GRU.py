import torch
import torch.nn as nn
from typing import Optional, List
import pandas as pd
from .base import BaseDeepLearningForecaster


class GRUModel(nn.Module):
    """GRU модель для прогнозирования временных рядов."""

    def __init__(self, input_size: int = 1, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.1, pred_len: int = 24):
        super().__init__()
        self.pred_len = pred_len
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.fc = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gru_out, _ = self.gru(x)
        gru_out = self.dropout(gru_out)
        output = self.fc(gru_out[:, -self.pred_len:, :])
        return output.squeeze(-1)


class GRUForecaster(BaseDeepLearningForecaster):
    """GRU модель для прогнозирования температуры масла."""

    def __init__(
            self,
            data: pd.DataFrame,
            target_col: str = 'oil_temperature',
            date_col: str = 'timestamp',
            feature_cols: Optional[List[str]] = None,
            seq_len: int = 96,
            pred_len: int = 24,
            hidden_size: int = 64,
            num_layers: int = 2,
            dropout: float = 0.1,
            batch_size: int = 32,
            epochs: int = 30,
            learning_rate: float = 0.001,
            device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        super().__init__(
            data=data,
            target_col=target_col,
            date_col=date_col,
            feature_cols=feature_cols,
            seq_len=seq_len,
            pred_len=pred_len,
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate,
            device=device
        )
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout

    def _build_model(self) -> nn.Module:
        return GRUModel(
            input_size=1,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            pred_len=self.pred_len
        )