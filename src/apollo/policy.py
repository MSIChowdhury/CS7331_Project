"""APOLLO policy network."""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


if torch is not None:

    class APOLLOPolicy(nn.Module):
        def __init__(self, feature_dim: int = 32, state_dim: int = 12, history_dim: int = 64):
            super().__init__()
            input_dim = feature_dim + state_dim + history_dim
            self.net = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )

        def forward(
            self,
            layer_features: torch.Tensor,
            tuning_state: torch.Tensor,
            history_embed: torch.Tensor,
        ) -> torch.Tensor:
            history_expanded = history_embed.expand(layer_features.size(0), -1)
            x = torch.cat([layer_features, tuning_state, history_expanded], dim=-1)
            return self.net(x).squeeze(-1)

else:

    class APOLLOPolicy:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError("torch is required for APOLLOPolicy")
