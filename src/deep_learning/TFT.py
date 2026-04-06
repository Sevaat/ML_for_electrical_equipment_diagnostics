import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List
import pandas as pd
from .base import BaseDeepLearningForecaster


class GatedResidualNetwork(nn.Module):
    """Gated Residual Network - ключевой компонент TFT."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.elu = nn.ELU()
        self.linear2 = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Linear(input_size, output_size) if input_size != output_size else nn.Identity()

        self.gate_linear = nn.Linear(output_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.skip(x)
        out = self.linear1(x)
        out = self.elu(out)
        out = self.dropout(out)
        out = self.linear2(out)
        gate = torch.sigmoid(self.gate_linear(out))
        out = gate * out + (1 - gate) * skip
        return out


class TemporalFusionTransformerModel(nn.Module):
    """Temporal Fusion Transformer модель."""

    def __init__(
            self,
            input_size: int = 1,
            hidden_size: int = 64,
            num_layers: int = 2,
            dropout: float = 0.1,
            seq_len: int = 96,
            pred_len: int = 24
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.pred_len = pred_len

        # LSTM encoder
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Gated Residual Network
        self.grn = GatedResidualNetwork(hidden_size, hidden_size, 1, dropout)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # LSTM encoding
        lstm_out, _ = self.lstm(x)
        lstm_out = self.dropout(lstm_out)

        # Берем последние pred_len шагов
        lstm_out = lstm_out[:, -self.pred_len:, :]

        # Gated combination
        output = self.grn(lstm_out)

        return output.squeeze(-1)


class TemporalFusionTransformerForecaster(BaseDeepLearningForecaster):
    """TFT модель для прогнозирования температуры масла."""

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
        return TemporalFusionTransformerModel(
            input_size=1,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            seq_len=self.seq_len,
            pred_len=self.pred_len
        )