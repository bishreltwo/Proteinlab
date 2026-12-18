"""5-р алхам: загварууд — цонхтой MLP (суурь), dilated CNN, CNN+BiLSTM/Transformer.

Бүх загвар (B, L, D) шинж ба (B, L) mask авч (B, L, 3) логит буцаана.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

N_CLASSES = 3


class WindowMLP(nn.Module):
    """Суурь загвар: ±w хөршийн шинжийг нийлүүлж MLP-ээр ангилна."""

    def __init__(self, dim: int, window: int = 13, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        assert window % 2 == 1, "цонх сондгой байх ёстой"
        self.window = window
        self.net = nn.Sequential(
            nn.Linear(dim * window, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, N_CLASSES),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        pad = self.window // 2
        # (B, L, D) -> (B, D, L) -> гулсах цонх -> (B, L, W*D)
        z = x.transpose(1, 2)
        z = nn.functional.pad(z, (pad, pad))
        z = z.unfold(dimension=2, size=self.window, step=1)        # (B, D, L, W)
        z = z.permute(0, 2, 1, 3).flatten(2)
        return self.net(z)


class ConvBlock(nn.Module):
    """Үлдэгдэл холболттой (residual) 1D конволюцийн блок."""

    def __init__(self, ch: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.conv = nn.Conv1d(ch, ch, kernel, padding=pad, dilation=dilation)
        self.norm = nn.BatchNorm1d(ch)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.drop(self.act(self.norm(self.conv(z))))


class DilatedCNN(nn.Module):
    """Dilation 1,2,4,8 — өргөн контекстийг цөөн параметрээр хардаг."""

    def __init__(self, dim: int, channels: int = 128, kernel: int = 5,
                 dilations=(1, 2, 4, 8), dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Conv1d(dim, channels, 1)
        self.blocks = nn.ModuleList(
            ConvBlock(channels, kernel, d, dropout) for d in dilations)
        self.out = nn.Conv1d(channels, N_CLASSES, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        z = x.transpose(1, 2)
        if mask is not None:
            z = z * mask.unsqueeze(1)          # padding-ийг BatchNorm-д оруулахгүй
        z = self.inp(z)
        for block in self.blocks:
            z = block(z)
            if mask is not None:
                z = z * mask.unsqueeze(1)
        return self.out(z).transpose(1, 2)


class CNNBiLSTM(nn.Module):
    """CNN-ээр локал хээ, BiLSTM-ээр хол зайн хамаарлыг авна."""

    def __init__(self, dim: int, channels: int = 128, hidden: int = 128,
                 layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.front = nn.Sequential(
            nn.Conv1d(dim, channels, 5, padding=2), nn.BatchNorm1d(channels), nn.ReLU())
        self.lstm = nn.LSTM(channels, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden * 2, N_CLASSES)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        z = x.transpose(1, 2)
        if mask is not None:
            z = z * mask.unsqueeze(1)
        z = self.front(z).transpose(1, 2)
        if mask is not None:
            lengths = mask.sum(1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                z, lengths, batch_first=True, enforce_sorted=False)
            z, _ = self.lstm(packed)
            z, _ = nn.utils.rnn.pad_packed_sequence(
                z, batch_first=True, total_length=x.shape[1])
        else:
            z, _ = self.lstm(z)
        return self.out(self.drop(z))


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.pe[:, : z.shape[1]]


class CNNTransformer(nn.Module):
    """CNN front-end + жижиг Transformer encoder."""

    def __init__(self, dim: int, channels: int = 128, heads: int = 4,
                 layers: int = 2, ff: int = 256, dropout: float = 0.2):
        super().__init__()
        self.front = nn.Sequential(
            nn.Conv1d(dim, channels, 5, padding=2), nn.BatchNorm1d(channels), nn.ReLU())
        self.pos = PositionalEncoding(channels)
        layer = nn.TransformerEncoderLayer(
            channels, heads, ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(channels, N_CLASSES)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        z = x.transpose(1, 2)
        if mask is not None:
            z = z * mask.unsqueeze(1)
        z = self.pos(self.front(z).transpose(1, 2))
        pad_mask = None if mask is None else ~mask
        z = self.encoder(z, src_key_padding_mask=pad_mask)
        return self.out(z)


MODELS = {
    "mlp": WindowMLP,
    "cnn": DilatedCNN,
    "cnn_bilstm": CNNBiLSTM,
    "cnn_transformer": CNNTransformer,
}


def build_model(name: str, dim: int, **kwargs) -> nn.Module:
    if name not in MODELS:
        raise KeyError(f"Үл мэдэгдэх загвар: {name}. Сонголт: {list(MODELS)}")
    return MODELS[name](dim, **kwargs)
