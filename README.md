# Jacobian Lens

**Local certificates are not global truths.** On July 19, 2026, Levent
Alpöge posted (using **Fable**) a degree-7 polynomial map R³→R³ with constant Jacobian
determinant −2 that is *not* injective — settling the 87-year-old Jacobian
conjecture in the negative for n = 3. I thought it was cool and wanted to build a fresh project on it, relating ML to Math. This repo turns that result into a
small, runnable lesson for ML practitioners who work with invertible
networks.

## What it does

```
python demo.py
```

1. **Symbolic verification (SymPy)** — computes det(J) fully symbolically
   (it is exactly −2) and evaluates the three colliding preimages of
   (−1/4, 0, 0) in exact arithmetic.
2. **Autograd verification (PyTorch)** — the same map as a torch function;
   `torch.autograd.functional.jacobian` recovers J, and det(J) is −2 to
   machine precision across 300 random points. (Autograd differentiates the
   computation graph exactly — it is not finite differences.)
3. **Collision detector** — a global-injectivity *falsifier*: sort-and-scan
   over image points to exhibit distinct inputs with identical outputs.
   It finds all three collisions instantly. The asymmetry is the lesson:
   a collision disproves injectivity; absence of collisions proves nothing.
4. **Flow probe** — honest framing: RealNVP coupling layers are invertible
   *by construction*, so Alpöge's map does not threaten them. What carries
   over is the habit of distrusting local certificates. We measure the
   float32 round-trip error ‖x − f⁻¹(f(x))‖ of a coupling layer as input
   magnitude grows: log|det J| stays tame while absolute reconstruction
   error grows with scale (fixed relative precision). In deep stacks with
   trained scale-nets this is exactly the regime where practical
   "exploding inverse" failures live.

## Why this is in an ML-systems portfolio

The workflow — take a 72-hour-old research result, verify it independently
two ways, build the minimal tool that extracts its engineering lesson, and
state precisely what the experiment does and does not show — is the
research-to-rigor loop, in miniature.

## Layout

```
src/counterexample.py   the map, symbolic + autograd checks, detector
src/flow_probe.py       coupling layer + inverse-error sweep
demo.py                 runs everything, prints the four result blocks
```

Requires: `sympy`, `torch` (CPU fine). No GPUs, no training, no claims
beyond what the code prints.
