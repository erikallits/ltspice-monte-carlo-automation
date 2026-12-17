"""
visualization.py
------------------
matplotlib-based plotting of Monte Carlo results: histograms, PDF/CDF
overlays, and a compact statistical-summary dashboard with yield annotation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .engine import MonteCarloResults, SweepResult
from .optimization import OptimizationResult
from .stability import AutoFitResult, KharitonovResult, stability_margin, transfer_function_to_latex


def _valid_values(results: MonteCarloResults, metric: str) -> np.ndarray:
    values = results.metrics[metric]
    mask = results.success & ~np.isnan(values)
    return values[mask]


def plot_histogram(
    results: MonteCarloResults,
    metric: str,
    bins: int = 30,
    lower_limit: Optional[float] = None,
    upper_limit: Optional[float] = None,
    ax: Optional[Axes] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Union[Figure, Axes]:
    """Histogram of one metric, annotated with its mean and (optionally) spec limits."""
    values = _valid_values(results, metric)
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(7, 4.5))
    if len(values) == 0:
        ax.text(0.5, 0.5, "no valid samples", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.hist(values, bins=bins, color="#4C72B0", edgecolor="white", alpha=0.9)
        ax.axvline(np.mean(values), color="black", linestyle="--", linewidth=1.2,
                   label=f"mean = {np.mean(values):.4g}")
        if lower_limit is not None:
            ax.axvline(lower_limit, color="#C44E52", linewidth=1.2, label=f"lower = {lower_limit:.4g}")
        if upper_limit is not None:
            ax.axvline(upper_limit, color="#C44E52", linewidth=1.2, label=f"upper = {upper_limit:.4g}")
        ax.legend(fontsize=8)
    ax.set_xlabel(metric)
    ax.set_ylabel("count")
    ax.set_title(f"{metric}  (n={len(values)})")
    if own_fig:
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        return fig
    return ax


def plot_pdf_cdf(
    results: MonteCarloResults,
    metric: str,
    bins: int = 40,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Side-by-side estimated PDF (histogram, density-normalized) and empirical CDF."""
    values = _valid_values(results, metric)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    if len(values) == 0:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "no valid samples", ha="center", va="center", transform=ax.transAxes)
    else:
        ax1.hist(values, bins=bins, density=True, color="#4C72B0", edgecolor="white", alpha=0.9)
        sorted_vals = np.sort(values)
        cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
        ax2.plot(sorted_vals, cdf, color="#55A868", linewidth=1.8)
        ax2.grid(alpha=0.3)

    ax1.set_title(f"PDF (estimated): {metric}")
    ax1.set_xlabel(metric)
    ax1.set_ylabel("density")
    ax2.set_title(f"CDF (empirical): {metric}")
    ax2.set_xlabel(metric)
    ax2.set_ylabel("cumulative probability")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_summary_dashboard(
    results: MonteCarloResults,
    metrics: Optional[List[str]] = None,
    limits: Optional[Dict[str, Dict[str, float]]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    Grid of histograms, one per metric. `limits`, if given, maps metric name
    to {"lower": ..., "upper": ...} spec limits, each optional; any metric
    with limits gets a yield-percentage annotation.
    """
    metrics = metrics or list(results.metrics.keys())
    limits = limits or {}
    n = len(metrics)
    ncols = min(3, n) or 1
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.8 * nrows), squeeze=False)

    for idx, metric in enumerate(metrics):
        ax = axes[idx // ncols][idx % ncols]
        lims = limits.get(metric, {})
        plot_histogram(results, metric, ax=ax, lower_limit=lims.get("lower"), upper_limit=lims.get("upper"))
        if "lower" in lims or "upper" in lims:
            y = results.compute_yield(metric, lims.get("lower"), lims.get("upper"))
            ax.text(0.02, 0.95, f"yield: {y:.1f}%", transform=ax.transAxes,
                    va="top", fontsize=9, color="#C44E52")

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle(
        f"Monte Carlo summary -- {results.n_success}/{results.n_samples} runs "
        f"succeeded ({results.yield_pct:.1f}%)", fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


# ---------------------------------------------------------------------------
# Trade-off analysis: 2D sweeps and optimization convergence
# ---------------------------------------------------------------------------

def plot_contour(
    sweep: SweepResult,
    metric: str,
    kind: str = "contourf",
    levels: int = 20,
    mark_best: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    2D contour/heatmap of `metric` over a sweep_2d() grid -- the "sweet
    spot" trade-off map. `kind`: "contourf" (smooth filled contours, implies
    interpolation between grid points) or "pcolormesh" (flat-shaded heatmap,
    one cell per actually-simulated point -- more honest about resolution
    for a coarse grid). `mark_best`: "max" or "min" to star the best point.
    """
    if kind not in ("contourf", "pcolormesh"):
        raise ValueError("kind must be 'contourf' or 'pcolormesh'")
    X, Y = np.meshgrid(sweep.values_x, sweep.values_y)
    Z = np.where(sweep.success, sweep.metrics[metric], np.nan)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    if kind == "contourf":
        cs = ax.contourf(X, Y, Z, levels=levels, cmap="viridis")
    else:
        cs = ax.pcolormesh(X, Y, Z, shading="nearest", cmap="viridis")
    fig.colorbar(cs, ax=ax, label=metric)

    if mark_best:
        best = sweep.best(metric, mode=mark_best)
        ax.plot(best[sweep.param_x], best[sweep.param_y], marker="*", markersize=18,
                color="red", markeredgecolor="black", linestyle="none",
                label=f"{mark_best} {metric} = {best[metric]:.4g}")
        ax.legend(loc="upper right")

    ax.set_xlabel(sweep.param_x)
    ax.set_ylabel(sweep.param_y)
    ax.set_title(f"{metric} vs {sweep.param_x} / {sweep.param_y}  "
                 f"({sweep.n_success}/{sweep.n_points} points ok)")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_surface_3d(
    sweep: SweepResult,
    metric: str,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """True 3D surface -- an alternative view of the same sweep_2d() data as plot_contour()."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 -- registers the '3d' projection

    X, Y = np.meshgrid(sweep.values_x, sweep.values_y)
    Z = np.where(sweep.success, sweep.metrics[metric], np.nan)

    fig = plt.figure(figsize=(8, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor="none", antialiased=True)
    ax.set_xlabel(sweep.param_x)
    ax.set_ylabel(sweep.param_y)
    ax.set_zlabel(metric)
    ax.set_title(f"{metric} surface over {sweep.param_x} / {sweep.param_y}")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_optimization_convergence(
    result: OptimizationResult,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Objective value vs. evaluation number -- shows whether/how fast CircuitOptimizer converged."""
    obj_values = [step.objective_value for step in result.history]
    fig, ax = plt.subplots(figsize=(7, 4))
    if obj_values:
        ax.plot(range(1, len(obj_values) + 1), obj_values, marker="o", markersize=3, linewidth=1)
        best_idx = int(np.argmin(obj_values))
        ax.axvline(best_idx + 1, color="#C44E52", linestyle="--", linewidth=1,
                   label=f"best @ evaluation {best_idx + 1}")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "no evaluations recorded", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("evaluation")
    ax.set_ylabel("objective value")
    ax.set_title("Optimization convergence")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_splane_stability(
    kharitonov: KharitonovResult,
    all_run_roots: Optional[List[np.ndarray]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    Plots roots on the s-plane: the 4 Kharitonov polynomials' roots (one
    marker style each, per the module docstring's stability_analysis.py
    interpretation notes) plus, optionally, every individual corner run's
    own roots underneath for direct comparison (pass e.g.
    [np.roots(row) for row in corner_result.stacked_den_coeffs()]).
    The imaginary axis is drawn as the stability boundary; shading marks
    the unstable (right-half-plane) region.
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    all_roots_for_scaling = list(kharitonov.roots.values())
    if all_run_roots:
        all_roots_for_scaling += list(all_run_roots)
    all_real = np.concatenate([r.real for r in all_roots_for_scaling])
    all_imag = np.concatenate([r.imag for r in all_roots_for_scaling])
    x_margin = 0.15 * (all_real.max() - all_real.min() + 1e-9)
    y_margin = 0.15 * (all_imag.max() - all_imag.min() + 1e-9)
    x_min, x_max = all_real.min() - x_margin, max(all_real.max() + x_margin, x_margin)
    y_min, y_max = all_imag.min() - y_margin, all_imag.max() + y_margin

    ax.axvspan(0, x_max, color="#C44E52", alpha=0.08, zorder=0, label="unstable (RHP)")
    ax.axvline(0, color="black", linewidth=1.2, zorder=1)

    if all_run_roots:
        for i, roots in enumerate(all_run_roots):
            ax.scatter(roots.real, roots.imag, marker=".", s=25, color="#888888",
                       alpha=0.5, zorder=2, label="individual corner runs" if i == 0 else None)

    markers = {"K1": "o", "K2": "s", "K3": "^", "K4": "D"}
    colors = {"K1": "#4C72B0", "K2": "#55A868", "K3": "#C44E52", "K4": "#8172B2"}
    for name in ("K1", "K2", "K3", "K4"):
        roots = kharitonov.roots[name]
        stable_txt = "stable" if kharitonov.stable[name] else "UNSTABLE"
        ax.scatter(roots.real, roots.imag, marker=markers[name], s=90, color=colors[name],
                   edgecolor="black", linewidth=0.8, zorder=3, label=f"{name} ({stable_txt})")

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Re(s)")
    ax.set_ylabel("Im(s)")
    verdict = "ROBUSTLY STABLE" if kharitonov.all_stable else "NOT CONFIRMED STABLE"
    ax.set_title(f"Kharitonov roots on the s-plane -- {verdict}")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_order_selection(auto_fit: AutoFitResult, save_path: Optional[Union[str, Path]] = None) -> Figure:
    """
    Fit residual (RSS) and information criterion (AIC/BIC) for every
    (num_order, den_order) candidate tried by auto_fit_transfer_function(),
    with the selected order marked. Use this to sanity-check an automatic
    order choice before trusting it -- e.g. confirm it isn't just sitting at
    the largest order tried (raise max_order if so) or on a razor-thin tie.
    """
    candidates = sorted(auto_fit.candidates, key=lambda c: (c.den_order, c.num_order))
    labels = [f"n{c.num_order}d{c.den_order}" for c in candidates]
    x = np.arange(len(candidates))
    best_idx = next(i for i, c in enumerate(candidates) if c is auto_fit.best)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.semilogy(x, [c.rss for c in candidates], marker="o", markersize=4, color="#4C72B0")
    ax1.axvline(best_idx, color="#C44E52", linestyle="--", linewidth=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=90, fontsize=7)
    ax1.set_ylabel("RSS (log scale)")
    ax1.set_title("Fit residual by candidate order")
    ax1.grid(alpha=0.3)

    ax2.plot(x, [c.aic for c in candidates], marker="o", markersize=4, label="AIC")
    ax2.plot(x, [c.bic for c in candidates], marker="s", markersize=4, label="BIC")
    ax2.axvline(best_idx, color="#C44E52", linestyle="--", linewidth=1,
                label=f"selected: num={auto_fit.best.num_order}, den={auto_fit.best.den_order}")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=90, fontsize=7)
    ax2.set_ylabel("information criterion")
    ax2.set_title(f"Order selection ({auto_fit.criterion.upper()})")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_stability_margin_histogram(
    den_coeffs_stack: np.ndarray,
    title: str = "Stability margin across samples",
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    Histogram of max(Re(pole)) per sample (stability_margin() in
    stability.py) -- negative is stable, positive is unstable, magnitude is
    rough distance from the boundary. Works for ANY extracted D(s)
    regardless of topology or which (if any) scalar metrics were also
    measured -- this is the natural thing to histogram for a purely
    stability-focused Monte Carlo run that has no other metric at all.
    """
    margins = stability_margin(den_coeffs_stack)
    frac_stable = float(np.mean(margins < 0)) if len(margins) else float("nan")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(margins, bins=30, color="#4C72B0", edgecolor="white", alpha=0.9)
    ax.axvline(0, color="#C44E52", linewidth=1.5, linestyle="--", label="stability boundary")
    ax.axvline(float(np.mean(margins)), color="black", linestyle=":", linewidth=1.2,
               label=f"mean = {np.mean(margins):.4g}")
    ax.set_xlabel("max(Re(pole))  --  negative = stable")
    ax.set_ylabel("count")
    ax.set_title(f"{title}\n{100 * frac_stable:.1f}% stable (n={len(margins)})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_temperature_stability_profile(
    temp_values: np.ndarray,
    den_coeffs_stack: np.ndarray,
    temp_label: str = "Temperature (C)",
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    Two panels: histogram of the temperature values actually sampled, and a
    scatter of temperature vs stability margin (max pole real part) with a
    linear trend line -- shows whether/how temperature pushes the system
    toward instability. Uses stability_margin() rather than any specific
    scalar metric, so this works regardless of circuit topology; `temp_values`
    and `den_coeffs_stack` must already be aligned to the same successful runs.
    """
    temp_values = np.asarray(temp_values, dtype=float)
    margins = stability_margin(den_coeffs_stack)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.hist(temp_values, bins=15, color="#d62728", edgecolor="black", alpha=0.7)
    if len(temp_values):
        ax1.axvline(float(np.mean(temp_values)), color="darkred", linestyle="--", linewidth=2,
                    label=f"mean = {np.mean(temp_values):.1f}")
        ax1.legend(fontsize=8)
    ax1.set_xlabel(temp_label)
    ax1.set_ylabel("count")
    ax1.set_title("Sampled temperature distribution")

    ax2.scatter(temp_values, margins, color="#d62728", edgecolors="k", alpha=0.75, s=30)
    ax2.axhline(0, color="black", linewidth=1, linestyle="--", label="stability boundary")
    if len(temp_values) > 1 and np.std(temp_values) > 0:
        coeffs = np.polyfit(temp_values, margins, 1)
        order = np.argsort(temp_values)
        ax2.plot(temp_values[order], np.poly1d(coeffs)(temp_values[order]),
                 "k--", linewidth=1.5, label="linear trend")
    ax2.set_xlabel(temp_label)
    ax2.set_ylabel("max(Re(pole))")
    ax2.set_title("Temperature vs stability margin")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_transfer_function_latex(
    num_coeffs,
    den_coeffs,
    title: str = "Fitted transfer function",
    subtitle: Optional[str] = None,
    variable: str = "s",
    sig_figs: int = 4,
    fontsize: int = 20,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    Renders H(s) = N(s)/D(s) as a typeset equation with a real fraction, in
    its own matplotlib figure (a separate window when shown interactively).

    The equation is generated entirely from the coefficient VALUES passed
    in via stability.transfer_function_to_latex() -- nothing is hardcoded,
    so a 1st-order and a 6th-order fit render correspondingly different
    equations automatically. Both arrays are highest-power-first, matching
    the rest of this library.

    Rendering uses matplotlib's built-in mathtext, so no LaTeX installation
    is required. `subtitle` is handy for carrying context that isn't part
    of the equation itself (selected order, RSS, condition number, ...).
    """
    latex = transfer_function_to_latex(num_coeffs, den_coeffs, variable=variable, sig_figs=sig_figs)

    # Width scales with the longest polynomial so long, high-order
    # equations don't run off the edge of the figure.
    longest = max(len(str(num_coeffs)), len(str(den_coeffs)))
    width = max(8.0, min(20.0, 6.0 + 0.10 * longest))
    fig = plt.figure(figsize=(width, 3.6))
    try:
        fig.canvas.manager.set_window_title(title)
    except Exception:
        pass  # headless/Agg backend has no window manager -- harmless

    fig.text(0.5, 0.94, title, ha="center", va="top", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.50, f"${latex}$", ha="center", va="center", fontsize=fontsize)
    if subtitle:
        fig.text(0.5, 0.07, subtitle, ha="center", va="bottom", fontsize=9, color="#555555")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig







def plot_symbolic_transfer_function(
    latex: str,
    title: str = "Analytical transfer function (from the schematic)",
    subtitle: Optional[str] = None,
    fontsize: int = 16,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    Typesets a LaTeX string (e.g. SymbolicTransferFunction.latex()) in its own
    figure/window. Uses matplotlib's mathtext, which covers what SymPy emits
    for rational H(s); if mathtext rejects an expression the raw string is
    shown instead so the window never comes up blank.
    """
    width = max(9.0, min(24.0, 5.0 + 0.045 * len(latex)))
    fig = plt.figure(figsize=(width, 3.8))
    try:
        fig.canvas.manager.set_window_title(title)
    except Exception:
        pass
    fig.text(0.5, 0.94, title, ha="center", va="top", fontsize=13, fontweight="bold")
    txt = fig.text(0.5, 0.50, f"${latex}$", ha="center", va="center", fontsize=fontsize)
    try:
        fig.canvas.draw()
    except Exception:
        txt.set_text(latex)
        txt.set_fontsize(10)
    if subtitle:
        fig.text(0.5, 0.07, subtitle, ha="center", va="bottom", fontsize=9, color="#555555")
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_analytical_vs_empirical(
    comparison,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Analytical (schematic MNA) vs empirical (fitted) transfer function",
) -> Figure:
    """
    Left: Bode magnitude/phase -- measured data (dots), exact analytical H(s)
    (solid), fitted H(s) (dashed). Right: pole-zero map of both on a symmetric-log
    s-plane (x = pole, o = zero; hollow = analytical, filled = empirical).
    `comparison` is a schematic_analysis.TransferFunctionComparison.
    """
    c = comparison
    if c.freq_hz is None:
        raise ValueError("comparison carries no frequency data to plot")
    f = c.freq_hz
    teal, red, gold = "#16697A", "#C0392B", "#B8860B"
    fig = plt.figure(figsize=(13, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
    ax_m = fig.add_subplot(gs[0, 0])
    ax_p = fig.add_subplot(gs[1, 0], sharex=ax_m)
    ax_s = fig.add_subplot(gs[:, 1])

    step = max(1, len(f) // 120)
    mag = lambda h: 20 * np.log10(np.maximum(np.abs(h), 1e-300))
    ph = lambda h: np.unwrap(np.angle(h)) * 180 / np.pi
    for ax, fn, lab in ((ax_m, mag, "Magnitude (dB)"), (ax_p, ph, "Phase (deg)")):
        if c.h_data is not None:
            ax.semilogx(f[::step], fn(c.h_data)[::step], "o", ms=3.5, color=gold, label="AC data")
        ax.semilogx(f, fn(c.h_analytical), "-", lw=1.8, color=teal, label="analytical (MNA)")
        ax.semilogx(f, fn(c.h_empirical), "--", lw=1.4, color=red, label="empirical (fit)")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    ax_p.set_xlabel("Frequency (Hz)")
    ax_m.legend(loc="best", fontsize=9)
    ax_m.set_title(f"{c.opamp_label}  |  verdict: {c.verdict}", fontsize=10)

    for matches, marker in ((c.pole_matches, "x"), (c.zero_matches, "o")):
        a = [m.analytical for m in matches if m.analytical is not None]
        e = [m.empirical for m in matches if m.empirical is not None]
        what = "poles" if marker == "x" else "zeros"
        # 'x' is an unfilled marker (colour only); 'o' is drawn hollow for analytical, filled for empirical.
        if a:
            kw = dict(color=teal, linewidths=2.0) if marker == "x" else dict(facecolors="none", edgecolors=teal, linewidths=1.8)
            ax_s.scatter([z.real for z in a], [z.imag for z in a], s=110, marker=marker, label=f"analytical {what}", **kw)
        if e:
            ax_s.scatter([z.real for z in e], [z.imag for z in e], s=30, marker=marker, color=red, label=f"empirical {what}")
    lin = max(10.0, 100 * 2 * np.pi * c.sweep_hz[0])   # wide linear core keeps ticks near the origin readable
    ax_s.set_xscale("symlog", linthresh=lin)
    ax_s.set_yscale("symlog", linthresh=lin)
    ax_s.axvline(0, color="#888", lw=0.8)
    ax_s.axhline(0, color="#888", lw=0.8)
    ax_s.set_xlabel("Re(s)  (rad/s, symlog)")
    ax_s.set_ylabel("Im(s)  (rad/s, symlog)")
    ax_s.set_title("s-plane", fontsize=10)
    ax_s.grid(alpha=0.3)
    ax_s.legend(fontsize=8, loc="best")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_transfer_function_equations(
    panels: Sequence[Tuple[str, str]],
    title: str = "Transfer function: analytical (from the schematic) vs empirical (fitted)",
    subtitle: Optional[str] = None,
    fontsize: float = 16.0,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    One figure with several typeset equations stacked under captions -- e.g. the
    exact symbolic H(s) derived by MNA, the same H(s) at the nominal component
    values, and the empirical H(s) fitted from the AC sweep.

    `panels` is a list of (caption, latex) pairs; every equation string comes
    from the code that produced it (SymbolicTransferFunction.latex() /
    .latex_numeric(), transfer_function_to_latex()), never hand-written. An
    equation wider than the figure is shrunk to fit; if mathtext rejects one,
    its raw LaTeX is shown instead so no panel is ever blank.
    """
    n = max(1, len(panels))
    fig = plt.figure(figsize=(16, 2.2 * n + 1.1))
    try:
        fig.canvas.manager.set_window_title(title)
    except Exception:
        pass
    top, bottom = 0.90, 0.06 if subtitle else 0.03
    fig.text(0.5, 0.975, title, ha="center", va="top", fontsize=14, fontweight="bold")
    band = (top - bottom) / n
    texts = []
    for i, (caption, latex) in enumerate(panels):
        y_hi = top - i * band
        fig.text(0.02, y_hi - 0.01, caption, ha="left", va="top", fontsize=10.5, fontweight="bold", color="#16697A")
        texts.append(fig.text(0.5, y_hi - band * 0.58, f"${latex}$", ha="center", va="center", fontsize=fontsize))
        if i:
            fig.add_artist(plt.Line2D([0.02, 0.98], [y_hi, y_hi], color="#CCCCCC", lw=0.8))
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for t, (_, latex) in zip(texts, panels):
            for _ in range(4):
                width = t.get_window_extent(renderer).width
                if width <= 0.95 * fig.bbox.width:
                    break
                t.set_fontsize(t.get_fontsize() * 0.95 * fig.bbox.width / width)
    except Exception:
        for t, (_, latex) in zip(texts, panels):
            t.set_text(latex)
            t.set_fontsize(9)
    if subtitle:
        fig.text(0.5, 0.012, subtitle, ha="center", va="bottom", fontsize=9, color="#555555")
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_analytical_monte_carlo(
    result,
    ltspice_margins: Optional[np.ndarray] = None,
    title: str = "Analytical Monte Carlo (vectorised, from the symbolic H(s))",
    max_scatter: int = 4000,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    Two panels for an AnalyticalMonteCarloResult: (left) histogram of the stability margin
    max(Re(pole)) over ALL samples, optionally overlaid with the LTspice Monte Carlo margins
    (density-normalised, since the sample counts differ by orders of magnitude); (right) the
    s-plane scatter of every pole (x) and zero (o) of a random subset of samples, which shows
    how the tolerances smear the nominal roots.
    """
    margins = np.asarray(result.margin, dtype=float)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    lt = None if ltspice_margins is None or not len(ltspice_margins) else np.asarray(ltspice_margins, dtype=float)
    pooled = margins if lt is None else np.concatenate([margins, lt])
    lo, hi = float(np.percentile(pooled, 0.05)), float(np.percentile(pooled, 99.95))
    pad = 0.15 * max(hi - lo, 1e-12)
    view = (lo - pad, hi + pad)
    ax1.hist(margins, bins=np.linspace(view[0], view[1], 90), density=True, color="#4C72B0", alpha=0.85,
             linewidth=0, label=f"analytical, N={len(margins):,}")
    if lt is not None:
        ax1.hist(lt, bins=np.linspace(view[0], view[1], 30), density=True, histtype="step",
                 color="#DD8452", linewidth=2.0, label=f"LTspice, N={len(lt):,}")
    if view[0] <= 0.0 <= view[1]:
        ax1.axvline(0.0, color="#C44E52", linestyle="--", linewidth=1.5, label="stability boundary")
    else:
        side = "right" if hi < 0 else "left"
        ax1.plot([], [], color="#C44E52", linestyle="--",
                 label=f"stability boundary (0) is off-scale to the {side}")
    ax1.set_xlim(*view)
    ax1.set_xlabel("max(Re(pole))  [rad/s]  --  negative = stable")
    ax1.set_ylabel("probability density")
    ax1.set_title(f"{100 * result.stable_fraction:.2f}% Hurwitz stable")
    ax1.legend(fontsize=8, loc="upper left")

    rng = np.random.default_rng(0)
    idx = rng.choice(result.n_samples, size=min(max_scatter, result.n_samples), replace=False)
    pl, zr = result.poles[idx].ravel(), result.zeros[idx].ravel()
    ax2.scatter(pl.real, pl.imag, s=4, alpha=0.25, color="#C44E52", label="poles")
    if zr.size:
        ax2.scatter(zr.real, zr.imag, s=4, alpha=0.25, color="#4C72B0", label="zeros")
    ax2.scatter(result.nominal_poles.real, result.nominal_poles.imag, marker="x", s=60, color="black", label="nominal")
    if result.nominal_zeros.size:
        ax2.scatter(result.nominal_zeros.real, result.nominal_zeros.imag, marker="o", s=60,
                    facecolors="none", edgecolors="black")
    ax2.axvline(0.0, color="grey", linewidth=0.8)
    ax2.axhline(0.0, color="grey", linewidth=0.8)
    ax2.set_xscale("symlog", linthresh=100.0)
    ax2.set_yscale("symlog", linthresh=100.0)
    ax2.set_xlabel("Re(s)  [rad/s]")
    ax2.set_ylabel("Im(s)  [rad/s]")
    ax2.set_title("pole/zero cloud (random subset)")
    ax2.legend(fontsize=8)
    fig.suptitle(f"{title}\n{result.n_samples:,} samples in {result.elapsed_s:.2f} s "
                 f"({result.samples_per_second:,.0f} samples/s); {result.opamp_label}", fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
