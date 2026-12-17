"""
analytical_monte_carlo.py
--------------------------
Monte Carlo stability analysis WITHOUT running LTspice per sample.

Idea
~~~~
schematic_analysis.derive_transfer_function() gives H(s) = N(s)/D(s) in closed form, with every
polynomial coefficient an explicit function of the component values:

        D(s) = d_n(R1..C2) s^n + ... + d_1(R1..C2) s + d_0(R1..C2)

Once those coefficient functions are compiled to NumPy (sympy.lambdify), one Monte Carlo sample is
nothing but "evaluate d_k at this draw of component values, then find the roots of D". Both steps
vectorise over thousands of samples at once:

  1. draw N values per component from the SAME Distribution objects the LTspice Monte Carlo uses
  2. evaluate every coefficient for all N draws in one NumPy call each
  3. build the N companion matrices as one (N, n, n) array and call numpy.linalg.eigvals once
     (the eigenvalues of the companion matrix are the roots of the polynomial)

There is no process start-up, no file I/O, no sweep and no curve fit, so 100,000 samples take
seconds where LTspice takes minutes for 500.

What it is NOT
~~~~~~~~~~~~~~
It analyses the circuit as the schematic's linear model describes it: resistors, capacitors,
inductors and an IDEAL or SINGLE-POLE op-amp (OpAmpModel). A vendor macromodel such as the LM741 has
extra internal dynamics that this model does not contain, and temperature dependence of a model is
not represented at all. Use it as a fast, exact-for-the-model companion to the LTspice Monte Carlo
(compare_margin_distributions() puts the two side by side), not as a replacement for it.

Numerics: the companion matrix is built in a frequency-scaled variable s = w_ref * sigma (w_ref = the
geometric mean of the nominal pole magnitudes), so coefficients that differ by 40 orders of magnitude
(1e-30 ... 1e8) become O(1) before the eigenvalue solve. This is the same normalisation idea as the
fitter in stability.py, and the reason this is as accurate as numpy.roots on a well-scaled polynomial.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .schematic_analysis import OpAmpSpec, SymbolicTransferFunction, _opamp_label, _opamp_model
from .stability import KharitonovResult, StabilityAnalysis, check_kharitonov_stability

_logger = logging.getLogger("ltspice_mc.analytical_monte_carlo")


# ---------------------------------------------------------------------------
# Coefficient functions (compiled once per transfer function / op-amp model)
# ---------------------------------------------------------------------------

@dataclass
class _CoefficientFunctions:
    symbols: List[str]                      # component names, the argument order of every function
    num_fns: List[Any]                      # highest power first
    den_fns: List[Any]


def _compile_coefficients(tf: SymbolicTransferFunction, opamp: OpAmpSpec) -> _CoefficientFunctions:
    """N(s) and D(s) as lists of NumPy-callable coefficient functions of the component values."""
    cache = tf.__dict__.setdefault("_fast_mc_cache", {})
    key = repr(_opamp_model(opamp))
    if key in cache:
        return cache[key]
    sp = tf.sp
    expr = tf.expression(opamp)
    model = _opamp_model(opamp)
    if model is not None and tf.netlist.opamps:
        expr = expr.subs({tf._a0: sp.Float(model.a0), tf._wp: sp.Float(model.wp)})
    num, den = sp.fraction(sp.cancel(sp.together(expr)))
    names = list(tf.symbols.keys())
    syms = [tf.symbols[n] for n in names]
    pn, pd = sp.Poly(num, tf.s), sp.Poly(den, tf.s)
    fns = _CoefficientFunctions(
        symbols=names,
        num_fns=[sp.lambdify(syms, c, "numpy") for c in pn.all_coeffs()],
        den_fns=[sp.lambdify(syms, c, "numpy") for c in pd.all_coeffs()],
    )
    cache[key] = fns
    return fns


def _eval_coefficients(fns: List[Any], args: Sequence[np.ndarray], n: int) -> np.ndarray:
    """(n_samples, len(fns)) array; constants from lambdify are broadcast to every sample."""
    cols = [np.broadcast_to(np.asarray(f(*args), dtype=float), (n,)) for f in fns]
    return np.stack(cols, axis=1)


def _batched_roots(coeffs: np.ndarray, w_ref: float) -> np.ndarray:
    """Roots of every row polynomial (highest power first) via companion matrices, in the scaled
    variable s = w_ref * sigma. Returns complex array (n_samples, degree)."""
    n_samples, n_coeff = coeffs.shape
    degree = n_coeff - 1
    if degree < 1:
        return np.empty((n_samples, 0), dtype=complex)
    powers = degree - np.arange(n_coeff)                       # exponent of s for each column
    scaled = coeffs * (w_ref ** powers)                        # a_k * w_ref**k
    monic = scaled[:, 1:] / scaled[:, :1]                      # divide by the leading coefficient
    comp = np.zeros((n_samples, degree, degree), dtype=float)
    comp[:, 0, :] = -monic
    if degree > 1:
        idx = np.arange(1, degree)
        comp[:, idx, idx - 1] = 1.0
    return np.linalg.eigvals(comp) * w_ref


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class AnalyticalMonteCarloResult:
    n_samples: int
    seed: int
    opamp_label: str
    parameters: Dict[str, np.ndarray]       # every component's sampled values (fixed ones are constant)
    sampled_names: List[str]
    num_coeffs: np.ndarray                  # (n, deg_num+1), scaled so that den is monic
    den_coeffs: np.ndarray                  # (n, deg_den+1), monic, highest power first
    poles: np.ndarray                       # (n, deg_den) complex
    zeros: np.ndarray                       # (n, deg_num) complex
    nominal_poles: np.ndarray
    nominal_zeros: np.ndarray
    elapsed_s: float
    notes: List[str] = field(default_factory=list)

    @property
    def margin(self) -> np.ndarray:
        """max Re(pole) per sample (negative = stable), same definition as stability.stability_margin."""
        return np.max(self.poles.real, axis=1) if self.poles.shape[1] else np.full(self.n_samples, -np.inf)

    @property
    def stable_mask(self) -> np.ndarray:
        return self.margin < 0

    @property
    def stable_fraction(self) -> float:
        return float(np.mean(self.stable_mask))

    @property
    def samples_per_second(self) -> float:
        return self.n_samples / self.elapsed_s if self.elapsed_s > 0 else float("inf")

    def stability_analysis(self) -> StabilityAnalysis:
        """The same StabilityAnalysis object the LTspice Monte Carlo produces (direct per-sample
        Hurwitz check plus Kharitonov on the coefficient min/max box), built from the exact D(s)."""
        lowest_first = self.den_coeffs[:, ::-1]
        bounds = list(zip(lowest_first.min(axis=0).tolist(), lowest_first.max(axis=0).tolist()))
        return StabilityAnalysis(
            source="monte_carlo", n_points=self.n_samples, n_success=self.n_samples,
            stable_mask=self.stable_mask, stable_fraction=self.stable_fraction,
            coeff_bounds=bounds, kharitonov=check_kharitonov_stability(bounds),
        )

    def summary(self) -> str:
        m = self.margin
        q = np.percentile(m, [1, 5, 50, 95, 99])
        lines = [
            f"Analytical Monte Carlo ({self.opamp_label}): {self.n_samples} samples in {self.elapsed_s:.2f} s "
            f"({self.samples_per_second:,.0f} samples/s), seed {self.seed}",
            f"  varied components: {', '.join(self.sampled_names)}",
            f"  Hurwitz stable: {int(self.stable_mask.sum())}/{self.n_samples} ({100 * self.stable_fraction:.3f}%)",
            f"  stability margin max Re(pole): min {m.min():.4g}, 1% {q[0]:.4g}, 5% {q[1]:.4g}, median {q[2]:.4g}, "
            f"95% {q[3]:.4g}, 99% {q[4]:.4g}, max {m.max():.4g}",
            f"  nominal poles: {self._fmt(self.nominal_poles)}",
        ]
        if self.nominal_zeros.size:
            lines.append(f"  nominal zeros: {self._fmt(self.nominal_zeros)}")
        for z_idx in range(self.zeros.shape[1]):
            col = self.zeros[:, z_idx]
            if np.abs(col.imag).mean() > 0 and np.abs(col.real).mean() < np.abs(col.imag).mean():
                lines.append(f"  zero #{z_idx + 1}: |Im| median {np.median(np.abs(col.imag)):.4g} rad/s "
                             f"(5-95%: {np.percentile(np.abs(col.imag), 5):.4g} .. {np.percentile(np.abs(col.imag), 95):.4g})")
        for n in self.notes:
            lines.append(f"  note: {n}")
        return "\n".join(lines)

    @staticmethod
    def _fmt(z: np.ndarray) -> str:
        return ", ".join(f"{v.real:.5g}{v.imag:+.4g}j" if abs(v.imag) > 1e-9 * max(abs(v), 1e-300) else f"{v.real:.5g}"
                         for v in np.sort_complex(z))


# ---------------------------------------------------------------------------
# The Monte Carlo itself
# ---------------------------------------------------------------------------

def _nominal_of(dist: Any) -> float:
    for attr in ("nominal", "mean"):
        if hasattr(dist, attr):
            return float(getattr(dist, attr))
    if hasattr(dist, "low") and hasattr(dist, "high"):
        return 0.5 * (float(dist.low) + float(dist.high))
    return float(np.median(dist.sample(1001, np.random.default_rng(0))))


def analytical_monte_carlo(
    tf: SymbolicTransferFunction,
    distributions: Dict[str, Any],
    n_samples: int = 100_000,
    values: Optional[Dict[str, float]] = None,
    opamp: OpAmpSpec = "ideal",
    seed: int = 42,
    chunk_size: int = 100_000,
) -> AnalyticalMonteCarloResult:
    """
    Vectorised Monte Carlo of a schematic-derived transfer function.

    distributions : {component InstName: Distribution}, e.g. the dict interactive_parameterize()
                    returns (Tolerance objects). Names that are not passive components of the
                    schematic (TEMP_C, ...) are ignored and reported in `notes`.
    values        : nominal values for components that have no distribution (and are not set in the
                    schematic).
    """
    t0 = time.perf_counter()
    net = tf.netlist
    passive_names = [e.name for e in net.passives]
    sampled = [n for n in passive_names if n in distributions]
    ignored = [n for n in distributions if n not in passive_names]
    if not sampled:
        raise ValueError("None of the given distributions matches a resistor/capacitor/inductor of the schematic. "
                         f"Components: {passive_names}; distributions: {list(distributions)}")

    nominal_vals = {n: _nominal_of(distributions[n]) for n in sampled}
    base = net.resolve_values({**nominal_vals, **(values or {})})          # raises MissingValuesError if unset
    nominal_for_w = {**base, **nominal_vals}
    nominal_poles = tf.poles(nominal_for_w, opamp)
    nominal_zeros = tf.zeros(nominal_for_w, opamp)
    mags = [abs(p) for p in nominal_poles if abs(p) > 0]
    w_ref = float(np.exp(np.mean(np.log(mags)))) if mags else 1.0

    fns = _compile_coefficients(tf, opamp)
    rng = np.random.default_rng(seed)
    draws: Dict[str, np.ndarray] = {}
    for n in sampled:                                                     # fixed order -> reproducible
        draws[n] = np.asarray(distributions[n].sample(n_samples, rng), dtype=float)
    params = {n: draws.get(n, np.full(n_samples, base[n])) for n in passive_names}
    if any((v <= 0).any() for v in params.values()):
        raise ValueError("A sampled component value is <= 0 (a distribution is too wide for a positive R/C/L). "
                         "Add bounds, e.g. Gaussian(..., min_value=0.1*nominal).")

    num_parts, den_parts, pole_parts, zero_parts = [], [], [], []
    for lo in range(0, n_samples, chunk_size):
        hi = min(n_samples, lo + chunk_size)
        args = [params[name][lo:hi] for name in fns.symbols]
        den = _eval_coefficients(fns.den_fns, args, hi - lo)
        num = _eval_coefficients(fns.num_fns, args, hi - lo)
        lead = den[:, :1]
        den_parts.append(den / lead)
        num_parts.append(num / lead)
        pole_parts.append(_batched_roots(den, w_ref))
        zero_parts.append(_batched_roots(num, w_ref))

    notes = []
    if ignored:
        notes.append(f"distributions ignored (not schematic components): {', '.join(ignored)}")
    if tf.netlist.opamps and _opamp_model(opamp) is None:
        notes.append("ideal op-amp: the op-amp's own bandwidth/poles are not in this model")
    return AnalyticalMonteCarloResult(
        n_samples=n_samples, seed=seed,
        opamp_label=_opamp_label(_opamp_model(opamp)) if tf.netlist.opamps else "passive network (no op-amp)",
        parameters=params, sampled_names=sampled,
        num_coeffs=np.concatenate(num_parts), den_coeffs=np.concatenate(den_parts),
        poles=np.concatenate(pole_parts), zeros=np.concatenate(zero_parts),
        nominal_poles=nominal_poles, nominal_zeros=nominal_zeros,
        elapsed_s=time.perf_counter() - t0, notes=notes,
    )


def compare_margin_distributions(
    analytical_margin: np.ndarray, empirical_margin: np.ndarray,
    label_a: str = "analytical Monte Carlo", label_b: str = "LTspice Monte Carlo",
) -> str:
    """Side-by-side percentiles of the stability margin from two Monte Carlo runs. They use different
    random streams and different models of the op-amp, so compare the SHAPE and location of the
    distributions, not individual samples."""
    a, b = np.asarray(analytical_margin, float), np.asarray(empirical_margin, float)
    pct = [1, 5, 25, 50, 75, 95, 99]
    qa, qb = np.percentile(a, pct), np.percentile(b, pct)
    lines = [f"Stability margin max Re(pole), percentiles ({len(a)} vs {len(b)} samples):",
             f"  {'percentile':>10s} {label_a:>26s} {label_b:>22s}   rel. difference"]
    for p, x, y in zip(pct, qa, qb):
        rel = abs(x - y) / max(abs(x), abs(y), 1e-300)
        lines.append(f"  {p:>9d}% {x:>26.5g} {y:>22.5g}   {100 * rel:9.2f}%")
    return "\n".join(lines)


def analytical_at_samples(
    tf: SymbolicTransferFunction,
    parameters: Dict[str, Any],
    values: Optional[Dict[str, float]] = None,
    opamp: OpAmpSpec = "ideal",
    chunk_size: int = 100_000,
) -> AnalyticalMonteCarloResult:
    """
    Evaluates the schematic-derived H(s) at GIVEN component values -- e.g. the exact values an
    LTspice Monte Carlo drew (`MonteCarloResults.parameters`) -- instead of drawing new ones.
    Row i of the result is then directly comparable with LTspice run i, which removes the random
    stream from the comparison and leaves only model differences (op-amp macromodel, fit error).
    """
    t0 = time.perf_counter()
    net = tf.netlist
    passive_names = [e.name for e in net.passives]
    given = [n for n in passive_names if n in parameters]
    if not given:
        raise ValueError(f"None of the given parameter arrays matches a component of the schematic "
                         f"({passive_names}); got {list(parameters)}")
    arrays = {n: np.asarray(parameters[n], dtype=float) for n in given}
    n_samples = len(next(iter(arrays.values())))
    if any(len(a) != n_samples for a in arrays.values()):
        raise ValueError("All parameter arrays must have the same length.")
    medians = {n: float(np.median(a)) for n, a in arrays.items()}
    base = net.resolve_values({**medians, **(values or {})})
    nominal_for_w = {**base, **medians}
    nominal_poles = tf.poles(nominal_for_w, opamp)
    nominal_zeros = tf.zeros(nominal_for_w, opamp)
    mags = [abs(p) for p in nominal_poles if abs(p) > 0]
    w_ref = float(np.exp(np.mean(np.log(mags)))) if mags else 1.0
    params = {n: arrays.get(n, np.full(n_samples, base[n])) for n in passive_names}
    if any((v <= 0).any() for v in params.values()):
        raise ValueError("A given component value is <= 0.")
    fns = _compile_coefficients(tf, opamp)
    num_parts, den_parts, pole_parts, zero_parts = [], [], [], []
    for lo in range(0, n_samples, chunk_size):
        hi = min(n_samples, lo + chunk_size)
        args = [params[name][lo:hi] for name in fns.symbols]
        den = _eval_coefficients(fns.den_fns, args, hi - lo)
        num = _eval_coefficients(fns.num_fns, args, hi - lo)
        lead = den[:, :1]
        den_parts.append(den / lead)
        num_parts.append(num / lead)
        pole_parts.append(_batched_roots(den, w_ref))
        zero_parts.append(_batched_roots(num, w_ref))
    return AnalyticalMonteCarloResult(
        n_samples=n_samples, seed=-1,
        opamp_label=_opamp_label(_opamp_model(opamp)) if tf.netlist.opamps else "passive network (no op-amp)",
        parameters=params, sampled_names=given,
        num_coeffs=np.concatenate(num_parts), den_coeffs=np.concatenate(den_parts),
        poles=np.concatenate(pole_parts), zeros=np.concatenate(zero_parts),
        nominal_poles=nominal_poles, nominal_zeros=nominal_zeros,
        elapsed_s=time.perf_counter() - t0,
        notes=["evaluated at externally supplied component values (no random draw)"],
    )


def compare_per_sample(analytical_margin: np.ndarray, empirical_margin: np.ndarray) -> str:
    """Sample-by-sample comparison of two margin vectors computed from the SAME component values."""
    a, b = np.asarray(analytical_margin, float), np.asarray(empirical_margin, float)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    d = b - a
    rel = np.abs(d) / np.maximum(np.abs(a), 1e-300)
    corr = float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else float("nan")
    return "\n".join([
        f"Per-sample comparison on the SAME component values ({len(a)} samples):",
        f"  LTspice - analytical margin: mean {d.mean():+.4g}, std {d.std():.4g}, "
        f"max |diff| {np.abs(d).max():.4g} rad/s",
        f"  relative difference: median {100 * np.median(rel):.4f}%, 95th pct {100 * np.percentile(rel, 95):.4f}%, "
        f"max {100 * rel.max():.4f}%",
        f"  correlation of the two margins: {corr:.6f}",
        "  (A small constant offset = op-amp macromodel / fit effect; a large or noisy difference = "
        "a real discrepancy worth investigating.)",
    ])
