"""Architecture classes copied verbatim from the frozen training snapshot."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class PeriodicEmbeddings(nn.Module):
    """Vectorized PLR-style periodic embeddings (Gorishniy et al., NeurIPS 2022)."""
    def __init__(self, n_num: int, n_freq: int = 16, embed_dim: int = 16, sigma: float = 0.1):
        super().__init__()
        self.n_num = n_num
        self.embed_dim = embed_dim
        self.freqs = nn.Parameter(torch.randn(n_num, n_freq) * sigma)
        self.weight = nn.Parameter(torch.empty(n_num, 2 * n_freq, embed_dim))
        self.bias = nn.Parameter(torch.zeros(n_num, embed_dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.act = nn.SiLU()

    def forward(self, x_num):
        # x_num: (B, n_num)
        v = 2.0 * math.pi * x_num.unsqueeze(-1) * self.freqs.unsqueeze(0)
        sc = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)  # (B, n_num, 2*n_freq)
        out = torch.einsum("bnk,nkd->bnd", sc, self.weight) + self.bias.unsqueeze(0)
        return self.act(out).flatten(1)


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.net(x)


class TabularMLP(nn.Module):
    def __init__(self, n_num: int, n_bin: int, out_dim: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        in_dim = n_num + n_bin
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x_num, x_bin=None):
        x = x_num if x_bin is None or x_bin.shape[1] == 0 else torch.cat([x_num, x_bin], dim=1)
        return self.net(x)


class TabularResNet(nn.Module):
    def __init__(self, n_num: int, n_bin: int, out_dim: int, hidden: int = 256, n_blocks: int = 3, dropout: float = 0.1):
        super().__init__()
        in_dim = n_num + n_bin
        self.stem = nn.Linear(in_dim, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, x_num, x_bin=None):
        x = x_num if x_bin is None or x_bin.shape[1] == 0 else torch.cat([x_num, x_bin], dim=1)
        return self.head(self.blocks(self.stem(x)))


class PLRResNet(nn.Module):
    def __init__(self, n_num: int, n_bin: int, out_dim: int, hidden: int = 256, n_blocks: int = 3,
                 n_freq: int = 16, embed_dim: int = 16, dropout: float = 0.1):
        super().__init__()
        self.plr = PeriodicEmbeddings(n_num, n_freq=n_freq, embed_dim=embed_dim) if n_num > 0 else None
        in_dim = (n_num * embed_dim if n_num > 0 else 0) + n_bin
        self.stem = nn.Linear(in_dim, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, x_num, x_bin=None):
        parts = []
        if self.plr is not None:
            parts.append(self.plr(x_num))
        if x_bin is not None and x_bin.shape[1] > 0:
            parts.append(x_bin)
        x = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        return self.head(self.blocks(self.stem(x)))


class GPRNet(nn.Module):
    """
    Out-of-Fold GBDT-Prior Periodic Residual Network (GPR-Net):
      z_hat = tau * z_tree + alpha(h) * delta_z(h)
    """
    def __init__(self, n_num: int, n_bin: int, out_dim: int, z_mean: np.ndarray, z_std: np.ndarray,
                 hidden: int = 256, n_blocks: int = 3, n_freq: int = 16, embed_dim: int = 16,
                 dropout: float = 0.1, use_plr: bool = True, use_gate: bool = True):
        super().__init__()
        self.out_dim = out_dim
        self.use_plr = use_plr
        self.use_gate = use_gate
        self.register_buffer("z_mean", torch.tensor(z_mean, dtype=torch.float32))
        self.register_buffer("z_std", torch.tensor(z_std, dtype=torch.float32))

        if n_num > 0 and use_plr:
            self.plr = PeriodicEmbeddings(n_num, n_freq=n_freq, embed_dim=embed_dim)
            num_feat_dim = n_num * embed_dim
        else:
            self.plr = None
            num_feat_dim = n_num

        # Trunk receives: encoded numerical + raw binary + standardized z_tree + tree entropy (1)
        in_dim = num_feat_dim + n_bin + out_dim + 1
        self.stem = nn.Linear(in_dim, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout) for _ in range(n_blocks)])
        self.norm_act = nn.Sequential(nn.BatchNorm1d(hidden), nn.SiLU())
        self.res_head = nn.Linear(hidden, out_dim)
        self.gate_head = nn.Linear(hidden, 1)
        nn.init.constant_(self.gate_head.bias, -1.0)
        # Initialize tau_raw so softplus(tau_raw) == 1.0
        self.tau_raw = nn.Parameter(torch.tensor(math.log(math.e - 1.0), dtype=torch.float32))

    def _tree_uncertainty(self, z_tree):
        if self.out_dim == 1:
            p = torch.sigmoid(z_tree).clamp(1e-6, 1.0 - 1e-6)
            return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
        p = torch.softmax(z_tree, dim=-1).clamp(1e-6, 1.0)
        return -(p * torch.log(p)).sum(dim=-1, keepdim=True)

    def forward(self, x_num, x_bin, z_tree, return_details: bool = False):
        parts = []
        if x_num.shape[1] > 0:
            parts.append(self.plr(x_num) if self.plr is not None else x_num)
        if x_bin is not None and x_bin.shape[1] > 0:
            parts.append(x_bin)
        z_norm = (z_tree - self.z_mean) / self.z_std
        u_tree = self._tree_uncertainty(z_tree)
        parts.extend([z_norm, u_tree])

        h = self.norm_act(self.blocks(self.stem(torch.cat(parts, dim=1))))
        delta_z = self.res_head(h)
        alpha = torch.sigmoid(self.gate_head(h)) if self.use_gate else torch.ones_like(z_tree[:, :1])
        tau = F.softplus(self.tau_raw)
        corr = alpha * delta_z
        z_hat = tau * z_tree + corr
        if return_details:
            return z_hat, alpha, corr, tau
        return z_hat


