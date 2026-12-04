---
name: sparse-ir-python-usage
description: Use when writing, reviewing, or debugging Python code that uses sparse-ir (the IR basis, sparse tau/Matsubara sampling, DLR, kernels, or SVE).
---

# Using sparse-ir from Python

`sparse-ir` is the Python wrapper around `libsparseir`; import it as
`sparse_ir`. The public entry points are `FiniteTempBasis`, `TauSampling`,
`MatsubaraSampling`, `DiscreteLehmannRepresentation`, `finite_temp_bases`,
and the kernel/SVE helpers in `sparse_ir.__all__`.

Read the repository's
[`llms.txt`](https://github.com/SpM-lab/sparse-ir/blob/mainline/doc/llms.txt)
for the compact list of conventions that cause silent errors.

## Choose the representation

- **IR basis** (`FiniteTempBasis`): default for a Green's function whose
  spectral support is inside `[-wmax, wmax]`. It gives compact coefficients,
  sparse tau points, and sparse Matsubara points.
- **DLR** (`DiscreteLehmannRepresentation(basis)`): a related basis with poles
  on the real-frequency axis, built from an IR basis. Choose it when the DLR
  structure is wanted, not as a drop-in replacement for IR coefficients: the
  coefficient vectors are different, and `from_IR`/`to_IR` convert between
  them.
- **SVE** (`SVEResult`, `compute`): usually reached through a basis. Reuse a
  `sve_result` (or pass the same one to `finite_temp_bases`) when constructing
  several bases with the same kernel type and `lambda_ = beta*wmax`. The check
  does not require the same `beta`, `wmax` or `eps`: a different `beta`/`wmax`
  split with the same product and a different `eps` are accepted (a looser
  `eps` only limits the basis). Without it, each basis computes its own SVE.

## Minimal IR workflow

```python
import numpy as np
import sparse_ir

beta, wmax, eps = 10.0, 8.0, 1e-6
basis = sparse_ir.FiniteTempBasis("F", beta=beta, wmax=wmax, eps=eps)
tau = np.linspace(0.0, beta, 101, endpoint=False)
n = np.array([1, 3, 5, 7])

# Reduced Matsubara indices n = beta * nu / pi: odd for fermions.
omega = np.linspace(-wmax, wmax, 401)
rho = np.exp(-0.5 * omega**2) / np.sqrt(2.0 * np.pi)
domega = omega[1] - omega[0]
gl = -basis.s * (basis.v(omega) * rho).sum(axis=-1) * domega  # (basis.size,)
gtau = gl @ basis.u(tau)            # shape (len(tau),)
giv = gl @ basis.uhat(n)            # shape (len(n),), complex
```

`basis.u`, `basis.v`, and `basis.uhat` put the function axis first:
`basis.u(x)` has shape `(basis.size,) + np.shape(x)`, so either
`gl @ basis.u(x)` or `basis.u(x).T @ gl` evaluates all functions.

## Sparse sampling

```python
stau = sparse_ir.TauSampling(basis)
gtau_points = stau.evaluate(gl)     # values at stau.sampling_points
gl_fit = stau.fit(gtau_points)      # back to basis coefficients

siv = sparse_ir.MatsubaraSampling(basis, positive_only=True)
giv_points = siv.evaluate(gl)       # complex128, non-negative n only
gl_fit = siv.fit(giv_points)        # complex128 with zero imaginary part
```

- `evaluate(values, axis=0)` and `fit(values, axis=0)` transform one axis;
  use `axis=-1` for batch-last arrays.
- Sampling points keep the order supplied by the caller. Default tau points
  are in `(0, beta)` unless `use_positive_taus=False`.
- `MatsubaraSampling` points are reduced integers `n`, never angular
  frequencies `nu`.
- `positive_only=True` requires `G(-i nu) = conj(G(i nu))`, i.e. real IR
  coefficients. `evaluate` checks this for complex input; `fit` cannot check it
  and will silently return meaningless coefficients if the data violates the
  symmetry. Use `positive_only=False` for complex or unsymmetric data.
- `TauSampling` preserves real/complex input as `float64`/`complex128`;
  `MatsubaraSampling` always returns `complex128` from `evaluate` and `fit`.
- Inspect `sampling.cond` before trusting a fit that is close to the basis
  accuracy.

## DLR workflow

```python
dlr = sparse_ir.DiscreteLehmannRepresentation(basis)
c = dlr.from_IR(gl)                 # DLR coefficients, not IR coefficients
gtau = c @ dlr.u(tau)               # use dlr.u, not basis.u
gl = dlr.to_IR(c)
```

`dlr.u`/`dlr.uhat` are the DLR basis functions. They are not the IR functions
of the underlying basis. The default poles are the roots of `V_L`, which is a
heuristic; `dlr.accuracy` is inherited from the underlying IR basis.

## Other pitfalls

- Imaginary time is in `[-beta, beta]` (the physical domain is `[0, beta]`).
  Negative times follow `G(tau) = (-1)^zeta G(tau + beta)`; `+0.0`/`-0.0`
  are the one-sided limits `0+`/`0-`, so both cannot be sampling points at
  once.
- `eps` is the relative singular-value cutoff `S_l/S_0 >= eps`, not an absolute
  error. `basis.accuracy` is `S_L/S_0`, the first discarded singular value.
- `wmax` must cover the spectral support; `Lambda = beta*wmax`
  (`basis.lambda_`) controls basis size and conditioning.
- Fermionic (`"F"`) and bosonic (`"B"`) bases with the same parameters share
  `u`, `v`, and `s`; only `uhat` differs. Bosons use even `n` (including `0`),
  fermions odd `n`.
- The wrapper normalizes input to C-contiguous `float64`/`complex128` (and
  `int64` for `n`) before crossing the C boundary, so non-contiguous and narrow
  dtypes are accepted, but do not assume zero-copy or in-place mutation.

## References

- [llms.txt](https://github.com/SpM-lab/sparse-ir/blob/mainline/doc/llms.txt) — compact conventions and curated links.
- [README](https://github.com/SpM-lab/sparse-ir/blob/mainline/README.rst) — install and a GF(2) example.
- [API documentation](https://sparse-ir.readthedocs.io/en/latest/) — generated class reference.
- [Tutorial](https://spm-lab.github.io/sparse-ir-tutorial/) — complete many-body workflows.
- [Notation](https://spm-lab.github.io/sparse-ir-doc/src/notation.html) — signs and definitions shared by the libraries.
- [AGENTS.md](https://github.com/SpM-lab/sparse-ir/blob/mainline/AGENTS.md) — repository rules for coding agents.
