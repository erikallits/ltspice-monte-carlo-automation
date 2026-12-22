"""
General-purpose Monte Carlo + Corner + Kharitonov stability analysis for
ANY linear circuit LTspice can AC-simulate -- no assumption about topology,
component names, or system order. Only the CONFIG block below should need
editing for a different circuit; everything past it is generic.

Three genuinely different stability claims come out of this, printed and
plotted separately rather than collapsed into one verdict -- see
stability.py's module docstring for exactly what each one does and does
NOT tell you:
  1. Empirical Monte Carlo stability  -- statistical, from random sampling.
  2. Corner stability                 -- exhaustive over chosen extremes.
  3. Kharitonov robust stability      -- conservative independent-box bound.

The transfer function's order is never hand-specified: it's determined
ONCE automatically (auto_fit_transfer_function via determine_transfer_
function_order(), balancing fit quality against model complexity through
BIC/AIC) from a single nominal-parameter simulation, then reused as a FIXED
order for every Monte Carlo sample and every corner -- required for
Kharitonov's coefficient bounds to be meaningful at all. Inspect
order_selection.png before trusting the automatic choice, especially for
anything spec- or safety-relevant; automatic order selection from frequency
response data is a genuinely harder, less reliable problem than knowing
your circuit's structure. If you DO know it, stability.analytical_den_
single_pole / analytical_den_second_order (or your own formula) are exact
and preferable -- see the README.

Requires a local LTspice + spicelib install to actually run:
    pip install spicelib numpy matplotlib scipy
    python run_my_circuit.py
"""
import os
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

from ltspice_mc import (
    MonteCarloEngine, OpAmpModel, Uniform, analytical_monte_carlo, auto_fit_transfer_function,
    compare_margin_distributions, analytical_at_samples, compare_per_sample,
    compare_analytical_vs_empirical, derive_transfer_function, interactive_parameterize,
    make_fitted_extractor, parse_schematic, set_ac_analysis, set_resolved_band, transfer_function_to_latex,
)
from ltspice_mc.visualization import (
    plot_analytical_monte_carlo, plot_analytical_vs_empirical, plot_order_selection, plot_splane_stability,
    plot_stability_margin_histogram, plot_summary_dashboard, plot_symbolic_transfer_function,
    plot_transfer_function_equations,
    plot_temperature_stability_profile, plot_transfer_function_latex,
)

# =============================================================================
# CONFIG -- edit this block for your circuit; nothing below should need it.
# =============================================================================

# Which circuit to analyse. The script ASKS you for it when it starts (type or drag the .asc file
# into the window). You can also pass it directly, with optional switches:
#     python examples/run_my_circuit.py "C:\\Users\\erika\\Downloads\\circuit.asc"
#     python examples/run_my_circuit.py "my.asc" --out V(out) --in V(in) --no-temp --samples 200
# (--no-temp leaves the temperature out; --samples sets the LTspice Monte Carlo size.)
# The default below is only a last-resort fallback for non-interactive runs.
CIRCUIT_PATH = Path("circuit.asc")

# The names below are asked for interactively too (press Enter to accept the shown default).
OUT_SIGNAL = "V(vout)"               # transfer-function output node
IN_SIGNAL = "V(vin)"                 # input node; set to None to treat OUT_SIGNAL itself as H(s)

TEMP_RANGE_C = (-40.0, 125.0)        # set to None to leave temperature out entirely

MAX_ORDER = 6                        # ceiling for automatic order selection -- raise if
                                      # order_selection.png / the printed summary flags the
                                      # choice as sitting at this ceiling
ORDER_CRITERION = "bic"              # "bic" (parsimonious, recommended) or "aic"

# SPEED. The sweep is the biggest lever: a '.ac lin 100000 ...' line makes LTspice compute, Python read and the
# fitter process 100,000 points for EVERY sample. A log-spaced sweep of ~100 points per decade resolves poles and
# zeros better with ~250x fewer points. With AUTO_FIX_AC_SWEEP = True the '.ac' line is rewritten in the
# generated *_parameterized.asc copy only -- your own schematic is never modified. Pick the range to bracket
# your circuit with margin (at least a decade below/above the frequencies you care about). Set False to keep
# your own .ac line (a warning is printed if it is sparse or linear).
AUTO_FIX_AC_SWEEP = True
AC_SWEEP_POINTS_PER_DECADE = 100
AC_SWEEP_FSTART = 1.0
AC_SWEEP_FSTOP = 1e4

# How many LTspice runs go in parallel (each is a separate LTspice process; ~1 per CPU core is the sweet spot).
PARALLEL_SIMS = max(1, min(8, (os.cpu_count() or 2) - 1))

# Every figure is saved as a PNG in this folder (created if missing, relative to where you run the script).
OUTPUT_DIR = Path("results")

# Analytical vs empirical transfer function ---------------------------------
# Derives H(s) from the SCHEMATIC ALONE by symbolic modified nodal analysis
# (no simulator, no fitting), then compares its poles/zeros and frequency
# response with the H(s) fitted from the nominal LTspice AC sweep. Needs
# sympy (pip install sympy) and an .asc schematic; skipped with a note if
# either is missing. Component values come from the tolerances you chose
# in the parameter-discovery step.
RUN_ANALYTICAL = True
ANALYTICAL_OPAMP = "ideal"           # "ideal" (A -> infinity) or e.g. OpAmpModel(a0=2e5, gbw_hz=1e6)
                                      # The real op-amp macromodel (e.g. LM741) has extra internal
                                      # poles/zeros, so expect the empirical order to be >= analytical
                                      # unless the sweep stops well below them.
STABILITY_RESOLVED_BAND_ONLY = True   # judge stability from fitted roots inside the swept band only. A root far
                                      # above the sweep top is not resolved by the data (it only soaks up small
                                      # op-amp macromodel error), so it must not decide stable/unstable.
MAX_CONDITION_NUMBER = 1e10          # order-selection gate on the fit's condition number (see stability.py)
LTSPICE_SYMBOL_DIRS = []             # extra folders holding the .asy symbol files (op-amp pin layout);
                                      # the standard LTspice lib/sym folders are searched automatically.

NOMINAL_ONLY = False                 # stop after the nominal fit and the analytical comparison (seconds)
RUN_MONTE_CARLO = True
N_MC_SAMPLES = 500                   # LTspice Monte Carlo: ~0.4 s per sample (LTspice start-up cost), so keep it modest

# FAST analytical Monte Carlo: evaluates the schematic's exact symbolic H(s) for every random draw
# of the component values, fully vectorised in NumPy -- no LTspice involved, so 100,000+ samples
# take seconds. It models the schematic's linear circuit with an ideal (or single-pole) op-amp,
# NOT the real op-amp macromodel, so use it for the statistics of the passive-network tolerances
# and cross-check it against the LTspice Monte Carlo above (the script prints that comparison).
RUN_FAST_ANALYTICAL_MC = True
N_FAST_MC_SAMPLES = 200_000

RUN_CORNER_SWEEP = True
CORNER_POINTS_PER_PARAM = 3          # e.g. 3 -> (min, nominal, max) per component/temperature
MAX_CORNER_RUNS = 1000               # corners grow as points**parameters (7 parts + temperature, 3 points = 6561 runs).
                                      # If that would exceed this, the sweep drops to 2 points (just min/max -- the
                                      # extreme corners are what the robust-stability check needs) and, if still too
                                      # many, is skipped with a message.

# Optional additional scalar metrics, beyond stability -- e.g.:
#   EXTRA_METRICS = {"bandwidth_hz": lambda raw: compute_bandwidth(raw, OUT_SIGNAL, IN_SIGNAL)}
# Leave empty for a purely stability-focused run.
EXTRA_METRICS = {}

# =============================================================================


def build_corner_values(distributions, n_points=3):
    """n_points-corner set spanning each component's tolerance, taken
    directly from the Tolerance objects interactive_parameterize() already
    built -- no retyping component ranges by hand."""
    corners = {}
    for name, dist in distributions.items():
        delta = dist.nominal * dist.tolerance_pct / 100.0
        if n_points <= 1 or delta == 0:
            corners[name] = [dist.nominal]
        else:
            corners[name] = sorted(set(np.linspace(dist.nominal - delta, dist.nominal + delta, n_points).tolist()))
    return corners


def print_first_errors(errors, n_expected, label, limit=5):
    """Surfaces WHY runs failed, rather than leaving a bare 'no valid
    samples' for the user to puzzle over downstream in a plot."""
    failed = [(i, e) for i, e in enumerate(errors) if e is not None]
    if not failed:
        return
    print(f"[Note] {len(failed)} of {n_expected} {label} failed. First {min(limit, len(failed))} reason(s):")
    for i, e in failed[:limit]:
        print(f"    #{i}: {e}")


def preflight_schematic(path):
    """Cheap sanity checks BEFORE LTspice is launched, so a missing analysis directive, a missing
    ground, or a wrong node name is reported in plain words instead of as a hang or an empty run."""
    if Path(path).suffix.lower() != ".asc":
        return
    try:
        net = parse_schematic(path, extra_symbol_dirs=LTSPICE_SYMBOL_DIRS)
    except Exception as exc:  # noqa: BLE001 - advisory only
        print(f"[Preflight WARNING] could not read the schematic structure: {exc}")
        return
    print(f"[Preflight] {Path(path).resolve()}: {len(net.elements)} elements, nodes: {net.nodes + [net.ground]}")
    if net.ac_directive is None:
        print("[Preflight WARNING] no '.ac' directive found -- LTspice has no AC analysis to run, so there is no "
              "H(s) to fit. In LTspice add one (Simulate > Edit Simulation Cmd > AC Analysis), e.g. "
              "'.ac dec 100 1 1Meg'.")
    if net.dangling_pins:
        print(f"[Preflight WARNING] {net.dangling_pins} component pin(s) are not connected to any wire.")
    for sig in (OUT_SIGNAL, IN_SIGNAL):
        if sig:
            try:
                net.resolve_node(sig)
            except ValueError as exc:
                print(f"[Preflight WARNING] {sig}: {exc}")
    print()


def _node_of(signal):
    """'V(vout)' -> 'vout' (None stays None)."""
    if signal is None:
        return None
    return signal[2:-1] if signal.upper().startswith("V(") and signal.endswith(")") else signal


def run_analytical_comparison(schematic_path, distributions, freq, h, order_result):
    """Derive H(s) from the schematic by symbolic MNA and compare with the empirical fit.
    Never aborts the run: any problem is reported and the stability analysis carries on."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Analytical transfer function from the schematic (symbolic MNA) ===")
    if Path(schematic_path).suffix.lower() != ".asc":
        print("[Note] Analytical derivation needs an .asc schematic; skipped.\n")
        return
    try:
        net = parse_schematic(schematic_path, extra_symbol_dirs=LTSPICE_SYMBOL_DIRS)
        print(net.summary())
        values = {name: dist.nominal for name, dist in distributions.items() if name in {e.name for e in net.passives}}
        tf = derive_transfer_function(net, output=_node_of(OUT_SIGNAL), input_node=_node_of(IN_SIGNAL))
        print()
        print("Exact symbolic transfer function:")
        print("  " + tf.latex(ANALYTICAL_OPAMP))
        print(f"With the nominal component values ({', '.join(f'{k}={v:g}' for k, v in values.items())}):")
        print("  " + tf.latex_numeric(values, ANALYTICAL_OPAMP))
        print()
        comparison = compare_analytical_vs_empirical(
            tf, freq, h, values=values, opamp=ANALYTICAL_OPAMP, fit=order_result,
        )
        print(comparison.summary())
        plot_analytical_vs_empirical(comparison, save_path=OUTPUT_DIR / "analytical_vs_empirical.png")
        best = order_result.best
        plot_transfer_function_equations(
            [
                ("ANALYTICAL  -  exact, symbolic (modified nodal analysis of the schematic)", tf.latex(ANALYTICAL_OPAMP)),
                ("ANALYTICAL  -  same H(s) at the nominal component values", tf.latex_numeric(values, ANALYTICAL_OPAMP)),
                ("EMPIRICAL  -  fitted from the AC sweep "
                 f"(order num={best.num_order}, den={best.den_order}; fit round-off terms below 1e-8 relative are not shown)",
                 transfer_function_to_latex(best.num_coeffs, best.den_coeffs)),
            ],
            subtitle=f"{comparison.opamp_label}  |  verdict: {comparison.verdict}",
            save_path=OUTPUT_DIR / "transfer_functions_analytical_vs_empirical.png",
        )
        plot_symbolic_transfer_function(
            tf.latex(ANALYTICAL_OPAMP), subtitle="derived from the schematic by symbolic MNA",
            save_path=OUTPUT_DIR / "analytical_transfer_function.png",
        )
        print(f"Saved the analytical/empirical figures in {OUTPUT_DIR}/ (see transfer_functions_analytical_vs_empirical.png)\n")
    except ImportError as exc:
        print(f"[Note] {exc}\n")
    except Exception as exc:  # noqa: BLE001 - deliberately broad: this section is advisory
        print(f"[Note] Analytical derivation/comparison could not be completed: {type(exc).__name__}: {exc}\n")


def run_fast_analytical_mc(schematic_path, distributions, ltspice_stack=None, ltspice_params=None):
    """Vectorised Monte Carlo from the symbolic H(s); advisory -- never aborts the run."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== FAST analytical Monte Carlo: {N_FAST_MC_SAMPLES:,} samples (no LTspice) ===")
    if Path(schematic_path).suffix.lower() != ".asc":
        print("[Note] Needs an .asc schematic; skipped.\n")
        return
    try:
        net = parse_schematic(schematic_path, extra_symbol_dirs=LTSPICE_SYMBOL_DIRS)
        tf = derive_transfer_function(net, output=_node_of(OUT_SIGNAL), input_node=_node_of(IN_SIGNAL))
        res = analytical_monte_carlo(tf, distributions, n_samples=N_FAST_MC_SAMPLES, opamp=ANALYTICAL_OPAMP, seed=42)
        print(res.summary())
        sa = res.stability_analysis()
        print(sa.kharitonov.summary('analytical Monte Carlo: box over the exact D(s) coefficients'))
        ltspice_margins = None
        if ltspice_stack is not None:
            from ltspice_mc import stability_margin
            ltspice_margins = stability_margin(ltspice_stack)
            print()
            print(compare_margin_distributions(res.margin, ltspice_margins))
            print("(They use different random streams, and LTspice runs the real op-amp macromodel -- compare the "
                  "location and spread, not individual samples.)")
            if ltspice_params is not None:
                try:
                    at = analytical_at_samples(tf, ltspice_params, opamp=ANALYTICAL_OPAMP)
                    print()
                    print(compare_per_sample(at.margin, ltspice_margins))
                except Exception as exc:  # noqa: BLE001 - advisory
                    print(f"[Note] Per-sample cross-check skipped: {type(exc).__name__}: {exc}")
        plot_analytical_monte_carlo(res, ltspice_margins, save_path=OUTPUT_DIR / "analytical_monte_carlo.png")
        print("Saved analytical_monte_carlo.png\n")
    except ImportError as exc:
        print(f"[Note] {exc}\n")
    except Exception as exc:  # noqa: BLE001 - advisory section
        print(f"[Note] Fast analytical Monte Carlo could not be completed: {type(exc).__name__}: {exc}\n")


def _ask(prompt, default=""):
    """input() with a default; returns the default when there is no console (non-interactive runs)."""
    if not sys.stdin or not sys.stdin.isatty():
        return default
    try:
        answer = input(prompt).strip()
    except EOFError:
        return default
    return answer or default


def choose_circuit(cli_path=None):
    """Return the schematic to analyse: the command-line path if given, else ask the user."""
    if cli_path:
        return Path(cli_path)
    here = sorted(Path.cwd().glob("*.asc"))
    print("Which circuit do you want to analyse?")
    if here:
        print("  .asc files in this folder: " + ", ".join(f.name for f in here))
    default = str(CIRCUIT_PATH) if CIRCUIT_PATH.exists() else ""
    while True:
        raw = _ask("Path to your .asc file (type or drag it here)"
                   + (f" [Enter = {default}]" if default else "") + ": ", default)
        raw = raw.strip().strip('"').strip("'")
        if not raw:
            print("  Please give a path, e.g.  C:\\Users\\you\\Downloads\\circuit.asc")
            if not sys.stdin or not sys.stdin.isatty():
                return CIRCUIT_PATH
            continue
        path = Path(raw).expanduser()
        if path.exists():
            return path
        print(f"  '{path}' does not exist, try again.")
        if not sys.stdin or not sys.stdin.isatty():
            return path


def choose_signals(path):
    """Show the nodes found in the schematic and ask which is the output and which the input."""
    global OUT_SIGNAL, IN_SIGNAL
    if Path(path).suffix.lower() != ".asc":
        return
    try:
        net = parse_schematic(path, extra_symbol_dirs=LTSPICE_SYMBOL_DIRS)
    except Exception:  # noqa: BLE001 - the preflight reports the details
        return
    named = [n for n in net.nodes if n != net.ground]
    print("Nodes found in the schematic: " + ", ".join(named) if named else "No named nodes found.")
    default_out = _node_of(OUT_SIGNAL)
    if named and default_out not in named:
        default_out = named[-1]
    default_in = _node_of(IN_SIGNAL)
    if default_in not in named:
        default_in = next((n for n in named if n.lower() in ("vin", "in", "input")), "none")
    out = _ask(f"Output node (the transfer function is measured here) [{default_out}]: ", default_out)
    inp = _ask(f"Input node [{default_in}] (type 'none' if the output itself is H(s)): ", default_in)
    OUT_SIGNAL = f"V({_node_of(out)})"
    IN_SIGNAL = None if inp.lower() == "none" else f"V({_node_of(inp)})"
    print(f"Using output {OUT_SIGNAL}, input {IN_SIGNAL}\n")


def _parse_cli(argv):
    import argparse
    ap = argparse.ArgumentParser(description="Monte Carlo + stability analysis of an LTspice circuit.")
    ap.add_argument("circuit", nargs="?", help="path to the .asc schematic (asked for if omitted)")
    ap.add_argument("--out", dest="out_signal", help="output signal, e.g. V(vout)")
    ap.add_argument("--in", dest="in_signal", help="input signal, e.g. V(vin), or 'none'")
    ap.add_argument("--no-temp", action="store_true", help="leave temperature out of the Monte Carlo")
    ap.add_argument("--samples", type=int, help="number of LTspice Monte Carlo samples")
    ap.add_argument("--opamp", choices=("ideal", "finite"), help="analytical op-amp: ideal, or single-pole A0=2e5, GBW=1 MHz")
    ap.add_argument("--nominal-only", action="store_true", help="stop after the nominal fit + analytical comparison")
    ap.add_argument("--max-cond", type=float, help="condition-number gate for the order selection (default 1e10)")
    ap.add_argument("--all-roots", action="store_true", help="count every fitted root in the stability checks")
    return ap.parse_args(argv)


def main(argv=None):
    global CIRCUIT_PATH, OUT_SIGNAL, IN_SIGNAL, TEMP_RANGE_C, N_MC_SAMPLES
    global ANALYTICAL_OPAMP, NOMINAL_ONLY, MAX_CONDITION_NUMBER, STABILITY_RESOLVED_BAND_ONLY
    args = _parse_cli(sys.argv[1:] if argv is None else argv)
    if args.no_temp:
        TEMP_RANGE_C = None
    if args.samples:
        N_MC_SAMPLES = args.samples
    if args.opamp == "finite":
        ANALYTICAL_OPAMP = OpAmpModel(a0=2e5, gbw_hz=1e6)
    elif args.opamp == "ideal":
        ANALYTICAL_OPAMP = "ideal"
    NOMINAL_ONLY = args.nominal_only or NOMINAL_ONLY
    if args.max_cond:
        MAX_CONDITION_NUMBER = args.max_cond
    if args.all_roots:
        STABILITY_RESOLVED_BAND_ONLY = False
    CIRCUIT_PATH = choose_circuit(args.circuit)
    if args.out_signal or args.in_signal:
        if args.out_signal:
            OUT_SIGNAL = args.out_signal
        if args.in_signal:
            IN_SIGNAL = None if args.in_signal.lower() == "none" else args.in_signal
    else:
        choose_signals(CIRCUIT_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Analysing: {CIRCUIT_PATH.resolve()}\n")
    preflight_schematic(CIRCUIT_PATH)
    if not CIRCUIT_PATH.exists():
        print(f"[Error] '{CIRCUIT_PATH}' not found.")
        return

    print("--- Automatic component/parameter discovery ---")
    result = interactive_parameterize(CIRCUIT_PATH)
    if not result.distributions:
        print("[Error] No components selected for analysis. Exiting.")
        return
    print("Monte Carlo set-up (check this before the long run):")
    for name, dist in result.distributions.items():
        if hasattr(dist, "tolerance_pct"):
            print(f"  {name:<4s} nominal {dist.nominal:g}  +/-{dist.tolerance_pct:g} %  {getattr(dist, 'kind', '')}")
        else:
            print(f"  {name:<4s} {dist}")
    print()

    circuit_for_engine = result.output_path
    if AUTO_FIX_AC_SWEEP:
        try:
            circuit_for_engine = set_ac_analysis(
                result.output_path, sweep_type="dec", points=AC_SWEEP_POINTS_PER_DECADE,
                fstart=AC_SWEEP_FSTART, fstop=AC_SWEEP_FSTOP,
            )
            print(f"Rewrote .ac directive: dec {AC_SWEEP_POINTS_PER_DECADE} {AC_SWEEP_FSTART:g} {AC_SWEEP_FSTOP:g}\n")
        except ValueError as exc:
            print(f"[Note] Could not auto-fix the AC sweep ({exc}) -- continuing with your existing .ac directive.\n")

    # One engine for the whole script. enable_temperature_control() must be
    # called before ANY run()/run_corner_sweep() -- it queues the ".temp
    # {TEMP_C}" instruction that makes TEMP_C actually affect the simulation.
    engine = MonteCarloEngine(circuit_for_engine, parallel_sims=PARALLEL_SIMS)
    if TEMP_RANGE_C is not None:
        engine.enable_temperature_control()

    for name, dist in result.distributions.items():
        engine.add_parameter(name, dist)
    if TEMP_RANGE_C is not None:
        engine.add_parameter("TEMP_C", Uniform(*TEMP_RANGE_C), warn_if_undeclared=False)

    for metric_name, metric_fn in EXTRA_METRICS.items():
        engine.add_metric(metric_name, metric_fn)

    # -------------------------------------------------------------------
    # Determine the transfer function order ONCE, from a single simulation
    # at nominal parameter values. Every sample below reuses this fixed
    # order -- mixing orders across samples would make coefficient bounds
    # (and therefore Kharitonov) meaningless.
    # -------------------------------------------------------------------
    print(f"Determining transfer function order (max_order={MAX_ORDER}, criterion={ORDER_CRITERION})...")
    # One nominal simulation; its (freq, H) data feed BOTH the automatic order
    # selection and the analytical-vs-empirical comparison further down.
    t_nominal = time.time()
    nominal_freq, nominal_h = engine.simulate_nominal_ac(OUT_SIGNAL, IN_SIGNAL)
    t_nominal = time.time() - t_nominal
    print(f"Nominal run: {t_nominal:.1f} s, {len(nominal_freq)} frequency points; using {PARALLEL_SIMS} parallel LTspice runs below "
          f"(rough estimate: Monte Carlo ~{N_MC_SAMPLES * t_nominal / PARALLEL_SIMS / 60:.1f} min)")
    order_result = auto_fit_transfer_function(
        nominal_freq, nominal_h, max_order=MAX_ORDER, criterion=ORDER_CRITERION,
        max_condition_number=MAX_CONDITION_NUMBER,
    )
    print(order_result.summary())
    if STABILITY_RESOLVED_BAND_ONLY:
        set_resolved_band(float(np.max(nominal_freq)))
        n_out = int(np.sum(np.abs(order_result.best.poles) > 2 * np.pi * float(np.max(nominal_freq))))
        print(f"  Stability is judged from the fitted poles inside the sweep (<= {float(np.max(nominal_freq)):g} Hz); "
              f"{n_out} of the {len(order_result.best.poles)} fitted poles lie above it and are not counted.")
    print()

    plot_order_selection(order_result, save_path=OUTPUT_DIR / "order_selection.png")
    print("Saved order_selection.png -- inspect this before trusting the automatic order choice.\n")

    # The fitted H(s) itself, typeset as a real fraction in its own window.
    # Built from order_result.best's ACTUAL coefficients -- nothing hardcoded,
    # so this reflects whatever order/values the fit really produced.
    best = order_result.best
    plot_transfer_function_latex(
        best.num_coeffs, best.den_coeffs,
        title="Fitted transfer function H(s)",
        subtitle=(f"order: num={best.num_order}, den={best.den_order}  |  "
                  f"RSS={best.rss:.3g}  |  cond={best.condition_number:.3g}"),
        save_path=OUTPUT_DIR / "transfer_function.png",
    )
    print("Transfer function (from the fitted coefficients):")
    print(f"  {transfer_function_to_latex(best.num_coeffs, best.den_coeffs)}")
    print("Saved transfer_function.png (also opens in its own window at the end)\n")

    # -------------------------------------------------------------------
    # Analytical H(s) from the schematic (symbolic MNA) vs the fit above
    # -------------------------------------------------------------------
    if RUN_ANALYTICAL:
        # Parse the parameterized copy: same topology/geometry as your schematic, but every
        # selected component now carries its {name} and .param value.
        run_analytical_comparison(result.output_path, result.distributions, nominal_freq, nominal_h, order_result)

    if NOMINAL_ONLY:
        print("Stopping after the nominal run (--nominal-only).")
        return

    extract_den = make_fitted_extractor(
        OUT_SIGNAL, IN_SIGNAL, order_result.best.num_order, order_result.best.den_order,
    )

    # -------------------------------------------------------------------
    # PART 1: empirical Monte Carlo stability (+ any EXTRA_METRICS)
    # -------------------------------------------------------------------
    mc_results = None
    if RUN_MONTE_CARLO:
        print(f"=== Monte Carlo: {N_MC_SAMPLES} samples ===")
        start = time.time()
        mc_results = engine.run(n_samples=N_MC_SAMPLES, seed=42, extract_den_fn=extract_den)
        print(f"Completed in {time.time() - start:.1f}s")
        print(mc_results.summary())
        print_first_errors(mc_results.errors, N_MC_SAMPLES, "Monte Carlo runs")
        print()

        try:
            print(mc_results.stability_analysis().summary())
            print()
            mc_stack = mc_results.stacked_den_coeffs()
            plot_stability_margin_histogram(mc_stack, save_path=OUTPUT_DIR / "monte_carlo_stability_histogram.png")
            print("Saved monte_carlo_stability_histogram.png")

            if TEMP_RANGE_C is not None:
                temp_vals = np.array(mc_results.parameters["TEMP_C"])[mc_results.success]
                plot_temperature_stability_profile(
                    temp_vals, mc_stack, save_path=OUTPUT_DIR / "temperature_stability_profile.png",
                )
                print("Saved temperature_stability_profile.png")
        except ValueError as exc:
            print(f"[Note] Could not compute stability analysis/plots: {exc}")
        print()

        if mc_results.metrics:
            plot_summary_dashboard(mc_results, save_path=OUTPUT_DIR / "monte_carlo_dashboard.png")
            print("Saved monte_carlo_dashboard.png")

    # Fast analytical Monte Carlo (seconds, any sample count) + cross-check against the LTspice run
    if RUN_FAST_ANALYTICAL_MC:
        ltspice_stack, ltspice_params = None, None
        if mc_results is not None:
            try:
                ltspice_stack = mc_results.stacked_den_coeffs()
                ltspice_params = {k: np.asarray(v)[mc_results.success] for k, v in mc_results.parameters.items()}
                if any(len(v) != len(ltspice_stack) for v in ltspice_params.values()):
                    ltspice_params = None          # rows would not line up one-to-one with the fitted runs
            except ValueError:
                ltspice_stack = None
        run_fast_analytical_mc(result.output_path, result.distributions, ltspice_stack, ltspice_params)

    # -------------------------------------------------------------------
    # PART 2: exhaustive corner sweep + Kharitonov robust stability
    # -------------------------------------------------------------------
    if RUN_CORNER_SWEEP:
        n_params = len(result.distributions) + (1 if TEMP_RANGE_C is not None else 0)
        corner_points = CORNER_POINTS_PER_PARAM
        if corner_points ** n_params > MAX_CORNER_RUNS and corner_points > 2:
            print(f"[Note] {corner_points}^{n_params} = {corner_points ** n_params} corner runs is more than "
                  f"MAX_CORNER_RUNS={MAX_CORNER_RUNS}; using 2 points per parameter (min/max) = {2 ** n_params} runs.")
            corner_points = 2
        if corner_points ** n_params > MAX_CORNER_RUNS:
            print(f"[Note] Skipping the corner sweep: {corner_points}^{n_params} = {corner_points ** n_params} runs exceeds "
                  f"MAX_CORNER_RUNS={MAX_CORNER_RUNS}. Raise it, or select fewer components.")
            corner_points = None
        corner_values = build_corner_values(result.distributions, corner_points) if corner_points else None
        if corner_values is not None and TEMP_RANGE_C is not None:
            corner_values["TEMP_C"] = (sorted({TEMP_RANGE_C[0], TEMP_RANGE_C[1]}) if corner_points == 2
                                       else sorted({TEMP_RANGE_C[0], sum(TEMP_RANGE_C) / 2, TEMP_RANGE_C[1]}))
        if corner_values is not None:
            n_combos = 1
            for v in corner_values.values():
                n_combos *= len(v)
            print(f"=== Corner sweep: {' x '.join(str(len(v)) for v in corner_values.values())} = {n_combos} combinations ===")

            corner_results = engine.run_corner_sweep(corner_values=corner_values, extract_den_fn=extract_den)
            print(corner_results.summary())
            print_first_errors([r.error for r in corner_results.runs], n_combos, "corner runs")
            print()

            if corner_results.n_success == 0:
                print("[Error] No corner simulation succeeded -- check that OUT_SIGNAL/IN_SIGNAL "
                      "actually exist as node names in your circuit.")
            else:
                corner_stability = corner_results.stability_analysis()
                print(corner_stability.summary())
                print()

                stack = corner_results.stacked_den_coeffs()
                plot_splane_stability(
                    corner_stability.kharitonov,
                    all_run_roots=[np.roots(row) for row in stack],
                    save_path=OUTPUT_DIR / "kharitonov_splane.png",
                )
                print("Saved kharitonov_splane.png")

    print(f"\nAll PNG figures are in: {OUTPUT_DIR.resolve()}")
    plt.show()


if __name__ == "__main__":
    main()
