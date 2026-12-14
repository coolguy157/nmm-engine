"""
AlphaZero-style Residual Network and board/action encoding for the 23-position
Nine Men's Morris variant.
"""

from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from alphazero_game import (
    ACTION_SIZE,
    NUM_PLANES,
    NUM_POSITIONS,
    POS_TO_COORD,
    encode_move,
    encode_state,
    get_legal_moves,
    popcount,
)


class ResidualBlock(nn.Module):
    """Standard AlphaZero 3x3 convolutional residual block."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class AlphaZeroResNet(nn.Module):
    """Dual-headed policy + value residual network for Nine Men's Morris."""

    def __init__(
        self,
        in_channels: int = NUM_PLANES,
        channels: int = 64,
        num_blocks: int = 4,
        action_size: int = ACTION_SIZE,
        policy_mode: str = "factored",
    ):
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.num_blocks = num_blocks
        self.action_size = action_size
        self.policy_mode = policy_mode

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.res_blocks = nn.ModuleList([ResidualBlock(channels) for _ in range(num_blocks)])

        # Policy head
        self.policy_conv = nn.Conv2d(channels, 2, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        if policy_mode == "factored":
            self.policy_src = nn.Linear(2 * 7 * 7, 24)
            self.policy_dst = nn.Linear(2 * 7 * 7, 23)
            self.policy_cap = nn.Linear(2 * 7 * 7, 24)
        else:
            self.policy_fc = nn.Linear(2 * 7 * 7, action_size)

        # Value head
        self.value_conv = nn.Conv2d(channels, 1, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(7 * 7, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.stem(x)
        for block in self.res_blocks:
            out = block(out)

        p = F.relu(self.policy_bn(self.policy_conv(out)))
        p = p.flatten(start_dim=1)
        if self.policy_mode == "factored":
            src_l = self.policy_src(p)[:, :, None, None]
            dst_l = self.policy_dst(p)[:, None, :, None]
            cap_l = self.policy_cap(p)[:, None, None, :]
            policy_logits = (src_l + dst_l + cap_l).reshape(x.shape[0], self.action_size)
        else:
            policy_logits = self.policy_fc(p)

        v = F.relu(self.value_bn(self.value_conv(out)))
        v = v.flatten(start_dim=1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)

        return policy_logits, value

    @torch.no_grad()
    def predict(self, state_planes: np.ndarray) -> Tuple[np.ndarray, float]:
        """Run single-state inference returning (policy_logits, value)."""
        self.eval()
        tensor = torch.from_numpy(state_planes).unsqueeze(0)
        device = next(self.parameters()).device
        logits, val = self.forward(tensor.to(device))
        return logits.squeeze(0).cpu().numpy(), float(val.item())

    @torch.no_grad()
    def predict_batch(self, states_planes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run batched inference on shape (B, C, 7, 7) returning (logits, values)."""
        self.eval()
        tensor = torch.from_numpy(states_planes)
        device = next(self.parameters()).device
        logits, vals = self.forward(tensor.to(device))
        return logits.cpu().numpy(), vals.cpu().numpy()
