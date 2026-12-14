"""
AlphaZero-style Residual Network and board/action encoding for the 23-position
Nine Men's Morris variant.
"""

from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nmm_engine4_c import generate_drop_moves_c, generate_midgame_moves_c

# 7x7 spatial coordinates for the 23-position Morris variant board.
POS_TO_COORD: Tuple[Tuple[int, int], ...] = (
    (0, 0), (0, 3), (0, 6),          # 0, 1, 2
    (1, 1), (1, 3), (1, 5),          # 3, 4, 5
    (2, 2), (2, 4),                  # 6, 7
    (3, 0), (3, 1), (3, 2),          # 8, 9, 10
    (3, 4), (3, 5), (3, 6),          # 11, 12, 13
    (4, 2), (4, 3), (4, 4),          # 14, 15, 16
    (5, 1), (5, 3), (5, 5),          # 17, 18, 19
    (6, 0), (6, 3), (6, 6),          # 20, 21, 22
)

NUM_POSITIONS = 23
NUM_PLANES = 8
# Action space: (src_idx in 0..23 where 23=drop) * 23 (dst) * 24 (cap_idx in 0..23 where 23=no capture)
ACTION_SIZE = 24 * 23 * 24  # 13,248

_BOARD_MASK_PLANE = np.zeros((7, 7), dtype=np.float32)
for _r, _c in POS_TO_COORD:
    _BOARD_MASK_PLANE[_r, _c] = 1.0


def popcount(x: int) -> int:
    return x.bit_count()


def encode_move(my_bb: int, opp_bb: int, move: Tuple[int, int, bool, int, int]) -> int:
    """Encode an engine move tuple (new_my, new_opp, is_cap, src, dst) into [0, ACTION_SIZE)."""
    _, new_opp, is_cap, src, dst = move
    src_idx = 23 if src < 0 else src
    if is_cap:
        captured_bb = opp_bb & ~new_opp
        cap_idx = captured_bb.bit_length() - 1
    else:
        cap_idx = 23
    return (src_idx * 23 + dst) * 24 + cap_idx


def encode_state(
    my_bb: int,
    opp_bb: int,
    my_drops: int,
    opp_drops: int,
    ply: int = 0,
) -> np.ndarray:
    """Encode board state from the current player's perspective into shape (8, 7, 7)."""
    planes = np.zeros((NUM_PLANES, 7, 7), dtype=np.float32)

    for pos, (r, c) in enumerate(POS_TO_COORD):
        bit = 1 << pos
        if my_bb & bit:
            planes[0, r, c] = 1.0
        elif opp_bb & bit:
            planes[1, r, c] = 1.0

    planes[2] = _BOARD_MASK_PLANE
    planes[3].fill(my_drops / 9.0)
    planes[4].fill(opp_drops / 9.0)

    if my_drops == 0 and popcount(my_bb) == 3:
        planes[5].fill(1.0)
    if opp_drops == 0 and popcount(opp_bb) == 3:
        planes[6].fill(1.0)

    planes[7].fill(min(ply / 120.0, 1.0))
    return planes


def get_legal_moves(my_bb: int, opp_bb: int, my_drops: int) -> List[Tuple[int, int, bool, int, int]]:
    """Return legal moves using the Cython move generator."""
    if my_drops > 0:
        return generate_drop_moves_c(my_bb, opp_bb)
    return generate_midgame_moves_c(my_bb, opp_bb)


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
