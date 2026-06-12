"""History encoder for APOLLO policy conditioning."""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised only in minimal envs
    torch = None
    nn = None


if torch is not None:

    class HistoryEncoder(nn.Module):
        def __init__(self, feature_dim: int = 32, hidden_dim: int = 64, n_heads: int = 4, n_layers: int = 2):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.feature_proj = nn.Linear(feature_dim, hidden_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, n_layers)

        def forward(self, history: torch.Tensor | list) -> torch.Tensor:
            if isinstance(history, list):
                if not history:
                    return torch.zeros(1, self.hidden_dim)
                history = torch.tensor(history, dtype=torch.float32)
            if history.numel() == 0:
                return torch.zeros(1, self.hidden_dim, device=history.device)
            if history.dim() == 2:
                history = history.unsqueeze(0)
            tokens = self.feature_proj(history.float())
            encoded = self.transformer(tokens)
            return encoded.mean(dim=1)

else:

    class HistoryEncoder:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError("torch is required for HistoryEncoder")
