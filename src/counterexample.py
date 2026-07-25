"""
jacobian_lens.counterexample
============================
The Alpöge map (July 19, 2026): a polynomial map R^3 -> R^3 with CONSTANT
Jacobian determinant -2 that is NOT globally injective — the counterexample
that settled the Jacobian conjecture (n=3) in the negative.

Why it matters here: it is the cleanest possible demonstration that a
pointwise/local certificate (det J != 0 everywhere) does not imply a global
property (injectivity). This module verifies both facts two independent
ways: symbolically (SymPy) and numerically (PyTorch autograd).
"""

from __future__ import annotations

import sympy as sp
import torch

# ----------------------------- the map -----------------------------------

def F_sympy():
    """Return (variables, component expressions) for symbolic work."""
    x, y, z = sp.symbols("x y z")
    F1 = z * (1 + x * y) ** 3 + y**2 * (1 + x * y) * (4 + 3 * x * y)
    F2 = y + 3 * x * (1 + x * y) ** 2 * z + 3 * x * y**2 * (4 + 3 * x * y)
    F3 = 2 * x - 3 * x**2 * y - x**3 * z
    return (x, y, z), (F1, F2, F3)


def F_torch(p: torch.Tensor) -> torch.Tensor:
    """The same map as a differentiable torch function. p: (..., 3)."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    u = 1 + x * y
    f1 = z * u**3 + y**2 * u * (4 + 3 * x * y)
    f2 = y + 3 * x * u**2 * z + 3 * x * y**2 * (4 + 3 * x * y)
    f3 = 2 * x - 3 * x**2 * y - x**3 * z
    return torch.stack([f1, f2, f3], dim=-1)


# The three known colliding preimages of (-1/4, 0, 0).
COLLIDING_POINTS = [
    (0.0, 0.0, -0.25),
    (1.0, -1.5, 6.5),
    (-1.0, 1.5, 6.5),
]

# ------------------------- symbolic verification --------------------------

def symbolic_det() -> sp.Expr:
    """Fully symbolic det(J). Returns the constant -2."""
    (x, y, z), fs = F_sympy()
    J = sp.Matrix([[sp.diff(f, v) for v in (x, y, z)] for f in fs])
    return sp.simplify(sp.expand(J.det()))


def symbolic_collisions():
    """Exact-arithmetic images of the three preimages (all equal)."""
    (x, y, z), fs = F_sympy()
    out = []
    for p in COLLIDING_POINTS:
        subs = {x: sp.nsimplify(p[0]), y: sp.nsimplify(p[1]), z: sp.nsimplify(p[2])}
        out.append(tuple(sp.nsimplify(f.subs(subs)) for f in fs))
    return out


# ------------------------- autograd verification --------------------------

def autograd_jacobian(point) -> torch.Tensor:
    """
    J at a point via torch.autograd. For newcomers: autograd builds the
    exact derivative of the computation graph — this is NOT finite
    differences. jacobian(F, p) returns the 3x3 matrix dF_i/dp_j.
    """
    p = torch.tensor(point, dtype=torch.float64)
    return torch.autograd.functional.jacobian(F_torch, p)


def autograd_dets(n: int = 1000, scale: float = 3.0, seed: int = 0):
    """det(J) at n random points. Spoiler: all -2 to machine precision."""
    g = torch.Generator().manual_seed(seed)
    pts = (torch.rand((n, 3), generator=g, dtype=torch.float64) - 0.5) * 2 * scale
    dets = torch.stack(
        [torch.linalg.det(autograd_jacobian(tuple(p.tolist()))) for p in pts]
    )
    return dets


# --------------------------- the detector ---------------------------------

def collision_search(fn, points: torch.Tensor, tol: float = 1e-9):
    """
    Global-injectivity probe: evaluate fn on a point set, sort images,
    report distinct inputs whose images coincide within tol.

    This is a *falsifier*, not a certifier: it can prove NON-injectivity
    (by exhibiting a collision) but can never prove injectivity — which is
    exactly the asymmetry the Jacobian conjecture's failure teaches.
    """
    with torch.no_grad():
        imgs = fn(points)
    order = torch.argsort(imgs[:, 0])
    imgs_s, pts_s = imgs[order], points[order]
    hits = []
    for i in range(len(pts_s) - 1):
        j = i + 1
        while j < len(pts_s) and abs(imgs_s[j, 0] - imgs_s[i, 0]) <= tol:
            if (
                torch.norm(imgs_s[i] - imgs_s[j]) <= tol
                and torch.norm(pts_s[i] - pts_s[j]) > 1e-6
            ):
                hits.append((pts_s[i].tolist(), pts_s[j].tolist(), imgs_s[i].tolist()))
            j += 1
    return hits
