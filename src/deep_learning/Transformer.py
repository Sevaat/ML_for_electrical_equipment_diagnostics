import torch
import torch.nn as nn
import math
from typing import Optional, List
import pandas as pd
from .base import BaseDeepLearningForecaster


class PositionalEncoding(nn.Module):
    """Позиционное кодирование для Transformer."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerTimeSeriesModel(nn.Module):
    """Transformer модель для прогнозирования временных рядов."""

    def __init__(
            self,
            input_size: int = 1,
            d_model: int = 64,
            nhead: int = 4,
            num_encoder_layers: int = 3,
            dim_feedforward: int = 256,
            dropout: float = 0.1,
            seq_len: int = 96,
            pred_len: int = 24
    ):
        super().__init__()
        self.d_model = d_model
        self.pred_len = pred_len

        # Входной проекционный слой
        self.input_projection = nn.Linear(input_size, d_model)

        # Позиционное кодирование
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # Выходной слой
        self.output_projection = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]

        # Проекция входных данных
        x = self.input_projection(x)

        # Позиционное кодирование
        x = self.pos_encoding(x)

        # Transformer encoder
        x = self.transformer_encoder(x)

        # Берем последние pred_len шагов
        x = x[:, -self.pred_len:, :]

        # Выходная проекция
        output = self.output_projection(x)

        return output.squeeze(-1)


class TransformerForecaster(BaseDeepLearningForecaster):
    """Transformer модель для прогнозирования температуры масла."""

    def __init__(
            self,
            data: pd.DataFrame,
            target_col: str = 'oil_temperature',
            date_col: str = 'timestamp',
            feature_cols: Optional[List[str]] = None,
            seq_len: int = 96,
            pred_len: int = 24,
            d_model: int = 64,
            nhead: int = 4,
            num_encoder_layers: int = 3,
            dim_feedforward: int = 256,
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
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout

    def _build_model(self) -> nn.Module:
        return TransformerTimeSeriesModel(
            input_size=1,
            d_model=self.d_model,
            nhead=self.nhead,
            num_encoder_layers=self.num_encoder_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            seq_len=self.seq_len,
            pred_len=self.pred_len
        )