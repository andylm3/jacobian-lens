"""
jacobian_lens.flow_probe
========================
Honest framing: normalizing-flow layers (RealNVP couplings) are invertible
BY CONSTRUCTION — the Alpöge counterexample does not break them. What it
teaches is a habit of suspicion toward local certificates. Applied here:
a coupling layer's log-det is finite everywhere, yet its NUMERICAL inverse
can still degrade badly for extreme inputs (float precision, exp scaling).
We measure that: reconstruction error ||x - f^{-1}(f(x))|| as inputs grow.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Coupling(nn.Module):
    """
    Minimal RealNVP affine coupling on R^d (d even). Splits x into halves
    (x1, x2): y1 = x1 ; y2 = x2 * exp(s(x1)) + t(x1).
    Analytic inverse: x2 = (y2 - t(y1)) * exp(-s(y1)).
    log|det J| = sum(s(x1)) — always finite, so the 'certificate' always
    passes. The numerics are another story.
    """

    def __init__(self, d: int = 4, hidden: int = 32, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.d = d
        h = d // 2
        self.s = nn.Sequential(nn.Linear(h, hidden), nn.Tanh(), nn.Linear(hidden, h))
        self.t = nn.Sequential(nn.Linear(h, hidden), nn.Tanh(), nn.Linear(hidden, h))

    def forward(self, x):
        x1, x2 = x[..., : self.d // 2], x[..., self.d // 2 :]
        s = self.s(x1)
        y2 = x2 * torch.exp(s) + self.t(x1)
        return torch.cat([x1, y2], dim=-1), s.sum(dim=-1)  # (y, log|det J|)

    def inverse(self, y):
        y1, y2 = y[..., : self.d // 2], y[..., self.d // 2 :]
        x2 = (y2 - self.t(y1)) * torch.exp(-self.s(y1))
        return torch.cat([y1, x2], dim=-1)


def inverse_error_sweep(scales=(1, 10, 100, 1_000, 10_000, 100_000),
                        n: int = 2048, d: int = 4, dtype=torch.float32):
    """
    For inputs drawn at increasing magnitude, report:
      scale | mean log|det J| (the 'local certificate', always finite)
            | max reconstruction error (the global-numerical truth)
    """
    layer = Coupling(d=d).to(dtype)
    rows = []
    for sc in scales:
        x = (torch.randn(n, d, dtype=dtype)) * sc
        with torch.no_grad():
            y, logdet = layer(x)
            xr = layer.inverse(y)
            err = (x - xr).norm(dim=-1)
        rows.append({
            "scale": sc,
            "mean_logdet": float(logdet.mean()),
            "max_recon_err": float(err.max()),
            "mean_recon_err": float(err.mean()),
        })
    return rows
