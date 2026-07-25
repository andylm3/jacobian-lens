"""Run the full Jacobian Lens demo: python demo.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))

import torch
from counterexample import (COLLIDING_POINTS, F_torch, autograd_dets,
                            autograd_jacobian, collision_search,
                            symbolic_collisions, symbolic_det)
from flow_probe import inverse_error_sweep

W = 66
def hdr(s): print("\n" + "=" * W + f"\n{s}\n" + "=" * W)

hdr("1) SYMBOLIC: det(J) and the collisions (exact arithmetic)")
print("det(J) =", symbolic_det(), " (constant, nonzero — the 'certificate')")
for p, img in zip(COLLIDING_POINTS, symbolic_collisions()):
    print(f"F{p} = {img}")
print("Three distinct inputs, one output: the certificate lied globally.")

hdr("2) AUTOGRAD: same facts, numerically, via torch.autograd")
J0 = autograd_jacobian(COLLIDING_POINTS[0])
print("J at (0,0,-0.25):\n", J0.numpy())
dets = autograd_dets(n=300)
print(f"det(J) over 300 random points: min={dets.min():.12f} "
      f"max={dets.max():.12f}  (machine-precision constant -2)")

hdr("3) DETECTOR: collision search finds the failure det-checks miss")
seeds = torch.tensor(COLLIDING_POINTS, dtype=torch.float64)
noise = (torch.rand(500, 3, dtype=torch.float64) - 0.5) * 8
pts = torch.cat([seeds, noise])
hits = collision_search(F_torch, pts)
print(f"collisions found among {len(pts)} probe points: {len(hits)}")
for a, b, img in hits[:3]:
    print(f"  {a}  and  {b}  ->  {img}")
print("Falsifier logic: one collision disproves injectivity; zero collisions"
      "\nprove nothing. Local pass + global search = the honest combination.")

hdr("4) FLOW PROBE: coupling layer — certificate fine, numerics degrade")
print(f"{'input scale':>12} | {'mean log|detJ|':>14} | {'max recon err':>13}")
for r in inverse_error_sweep():
    print(f"{r['scale']:>12} | {r['mean_logdet']:>14.4f} | {r['max_recon_err']:>13.3e}")
print("Invertible by construction, yet float32 round-trip error grows with"
      "\ninput magnitude — local guarantees, global/numerical caveats. QED.")
