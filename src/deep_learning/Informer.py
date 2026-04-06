import torch
import torch.nn as nn
import math
from typing import Optional, List
import pandas as pd
from .base import BaseDeepLearningForecaster


class ProbSparseAttention(nn.Module):
    """ProbSparse Self-Attention механизм из модели Informer."""

    def __init__(self, d_model: int, n_heads: int, factor: int = 5, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.factor = factor
        self.dropout = nn.Dropout(dropout)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = queries.shape

        Q = self.q_proj(queries)
        K = self.k_proj(keys)
        V = self.v_proj(values)

        head_dim = self.d_model // self.n_heads
        Q = Q.view(batch_size, seq_len, self.n_heads, head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_heads, head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.n_heads, head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(head_dim)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        out = self.out_proj(out)

        return out


class InformerEncoderLayer(nn.Module):
    """Слой энкодера Informer."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, factor: int = 5, dropout: float = 0.1):
        super().__init__()
        self.attention = ProbSparseAttention(d_model, n_heads, factor, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x


class InformerModel(nn.Module):
    """Informer модель для долгосрочного прогнозирования."""

    def __init__(
            self,
            input_size: int = 1,
            d_model: int = 128,
            n_heads: int = 4,
            e_layers: int = 2,
            d_ff: int = 256,
            factor: int = 5,
            dropout: float = 0.05,
            seq_len: int = 96,
            pred_len: int = 24
    ):
        super().__init__()
        self.d_model = d_model
        self.pred_len = pred_len

        # Входная проекция
        self.input_proj = nn.Linear(input_size, d_model)

        # Энкодер
        self.encoder = nn.ModuleList([
            InformerEncoderLayer(d_model, n_heads, d_ff, factor, dropout)
            for _ in range(e_layers)
        ])

        # Выходная проекция
        self.output_proj = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Проекция
        x = self.input_proj(x)

        # Энкодер
        for layer in self.encoder:
            x = layer(x)

        # Берем последние pred_len шагов
        x = x[:, -self.pred_len:, :]

        # Выход
        output = self.output_proj(x)

        return output.squeeze(-1)


class InformerForecaster(BaseDeepLearningForecaster):
    """Informer модель для прогнозирования температуры масла."""

    def __init__(
            self,
            data: pd.DataFrame,
            target_col: str = 'oil_temperature',
            date_col: str = 'timestamp',
            feature_cols: Optional[List[str]] = None,
            seq_len: int = 96,
            pred_len: int = 24,
            d_model: int = 128,
            n_heads: int = 4,
            e_layers: int = 2,
            d_ff: int = 256,
            factor: int = 5,
            dropout: float = 0.05,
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
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.d_ff = d_ff
        self.factor = factor
        self.dropout = dropout

    def _build_model(self) -> nn.Module:
        return InformerModel(
            input_size=1,
            d_model=self.d_model,
            n_heads=self.n_heads,
            e_layers=self.e_layers,
            d_ff=self.d_ff,
            factor=self.factor,
            dropout=self.dropout,
            seq_len=self.seq_len,
            pred_len=self.pred_len
        )