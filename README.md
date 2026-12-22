# ltspice_mc

Circuit-agnostic Monte Carlo simulation framework for LTspice. Varies only
`.param` values (never component designators like R1/C1), runs LTspice in
parallel via spicelib, extracts KPIs from `.raw` output, and aggregates
everything in memory as NumPy arrays.

## Install

```bash
pip install spicelib numpy matplotlib
```

LTspice itself must be installed separately (Windows/macOS native, or Linux
via Wine) — spicelib auto-detects standard install paths.

## Quickstart

```python
from ltspice_mc import MonteCarloEngine, Gaussian, Uniform, compute_rms, compute_bandwidth

engine = MonteCarloEngine("my_circuit.asc", parallel_sims=8)
print(engine.discovered_parameters)          # every .param found, no component names needed

engine.add_parameter("R", Gaussian(mean=1000, std=10))
engine.add_parameter("C", Uniform(9e-9, 11e-9))
engine.add_metric("vout_rms", lambda raw: compute_rms(raw, "V(out)"))
engine.add_metric("bw", lambda raw: compute_bandwidth(raw, "V(out)", "V(in)"))

results = engine.run(n_samples=500, seed=42)
print(results.summary())
print("Yield:", results.compute_yield("bw", lower=1200, upper=2000), "%")

from ltspice_mc.visualization import plot_summary_dashboard
plot_summary_dashboard(results, limits={"bw": {"lower": 1200, "upper": 2000}}).savefig("summary.png")
```

Works identically for a `.asc` schematic or a plain SPICE netlist (`.net`/`.cir`) —
file type is auto-detected from the extension.

## Automatic component detection (no more hand-editing {R1} and .param lines)

`interactive_parameterize()` scans a netlist/schematic for standard 2-terminal R/C/L
components, shows you what it found, and asks *only* what it can't infer (include in MC?
tolerance? distribution?) — nominal values are read from the file automatically:

```python
from ltspice_mc import interactive_parameterize, MonteCarloEngine

result = interactive_parameterize("my_circuit.net")   # asks questions on stdin
# -> Detected resistor: R1 = 10k
#    Detected resistor: R2 = 4.7k
#    Detected capacitor: C1 = 100n
#    R1 (resistor), current value 10k:
#      Include in Monte Carlo? [Y/n]:
#      Nominal value [10k]:
#      Tolerance % [5]:
#      Distribution [uniform/gaussian] (default: uniform):
#    ...

engine = MonteCarloEngine(result.output_path, parallel_sims=8)
for ref, dist in result.distributions.items():
    engine.add_parameter(ref, dist)   # ready-made Tolerance() distributions, keyed by ref designator
```

Behind the scenes this rewrites `R1 in out 10k` → `R1 in out {R1}` and adds `.param R1=10000`
(or the equivalent `SYMATTR Value {R1}` + `TEXT ... !.param ...` for `.asc` files) — every other
line is left untouched. Already-parameterized components (`{...}`) are left alone; components
whose value isn't a plain number (model references, behavioral `R=<expr>` forms — a deliberately
out-of-scope 3-terminal case) are flagged and skipped rather than risk corrupting the circuit.
See `examples/auto_parameterize_and_run.py` for the full loop (detect → ask → rewrite → simulate).

## Component interdependency & circuit optimization

Three pieces, in `relationships.py` / `optimization.py` / `engine.sweep_2d()`:

**1. Explicit relationships** — derive one parameter from others instead of letting them drift independently:

```python
from ltspice_mc import Relationship, hold_rc_product_constant, resolve_with_relationships

# R adjusts automatically to keep R*C (and therefore fc) constant as C varies
hold_fc = Relationship(dependent="R", solve=hold_rc_product_constant("C", target_product=1e-4))
resolve_with_relationships({"C": 200e-9}, [hold_fc])   # -> {"C": 200e-9, "R": 500.0}
```

`hold_rc_product_constant` / `hold_cutoff_frequency_constant` cover the topology-independent RC case directly.
Q-factor and gain-bandwidth product genuinely depend on circuit topology (series RLC vs. Sallen-Key vs.
multiple-feedback, etc.) — there's no single correct formula for all of them, so define your own `Relationship`
the same way rather than trusting a one-size-fits-all built-in.

**2. Optimization** — `CircuitOptimizer` drives `scipy.optimize.minimize` through sequential LTspice runs:

```python
from ltspice_mc import CircuitOptimizer, OptimizationVariable, compute_bandwidth

optimizer = CircuitOptimizer("circuit.asc", free_variables=[
    OptimizationVariable("R", bounds=(200, 20000), series="E24"),   # snapped to a real E24 value every evaluation
    OptimizationVariable("C", bounds=(10e-9, 1e-6)),
])
result = optimizer.target(lambda raw: compute_bandwidth(raw, "V(out)", "V(in)"), target_value=2000.0)
print(result.summary())
```

`.minimize()` / `.maximize()` / `.target()` cover the common cases. Nelder-Mead is the default method because
E-series snapping makes the objective piecewise-constant, which gradient-based methods handle poorly; its
initial exploration step is deliberately widened (see `optimization.py`) so it can't get stuck reading a flat
E-series plateau as "already converged" right at the starting point.

**3. Trade-off maps** — `MonteCarloEngine.sweep_2d()` runs a full parameter grid in parallel and hands it to
`plot_contour()` / `plot_surface_3d()`:

```python
sweep = engine.sweep_2d("R", [300, 500, 750, 1000, 1500, 2200], "C", [20e-9, 47e-9, 100e-9, 220e-9])
plot_contour(sweep, "bandwidth_hz", mark_best="max").savefig("tradeoff.png")
```

See `examples/optimize_and_analyze_tradeoffs.py` for all three together.

## Temperature, Corner sweeps, and Kharitonov robust stability

`stability.py` extracts a transfer function's denominator D(s) for every combined Corner+Temperature
run and checks robust stability two complementary ways. **Read this before trusting a verdict:**

> Kharitonov's theorem applies exactly to coefficients that vary *independently* within a box. Your
> circuit's D(s) coefficients are NOT independent — they're all derived from the same handful of
> R/L/C/temperature values. A Kharitonov **pass** is a valid, genuinely useful robustness guarantee
> (it covers worse coefficient correlations than your circuit can actually produce). A Kharitonov
> **fail** does *not* by itself prove your real circuit is unstable — always cross-check with
> `check_all_runs_stable()`, which tests your actual simulated corners directly, no relaxation.

```python
from ltspice_mc import MonteCarloEngine, analytical_den_single_pole, check_all_runs_stable, check_kharitonov_stability
from ltspice_mc.visualization import plot_splane_stability

engine = MonteCarloEngine("circuit.asc")
engine.enable_temperature_control()  # adds `.temp {TEMP_C}` -- call before any run/sweep

extract_den = analytical_den_single_pole(lambda p: p["R"] * p["C"])  # D(s) = 1 + s*R*C, exact
result = engine.run_corner_sweep(
    corner_values={"R": [950, 1000, 1050], "C": [90e-9, 100e-9, 110e-9], "TEMP_C": [-40, 27, 125]},
    extract_den_fn=extract_den,
)

direct = check_all_runs_stable(result.stacked_den_coeffs())         # ground truth, your actual corners
kharitonov = check_kharitonov_stability(result.coefficient_bounds())  # conservative independent-box bound
plot_splane_stability(kharitonov).savefig("splane.png")
```

Two ways to get D(s) per run: **analytical** (`analytical_den_single_pole` / `analytical_den_second_order`
— exact, recommended whenever you know your topology) or **numerical least-squares fit**
(`fit_transfer_function_lstsq`, Levy's method via linear algebra, not a single scipy.signal call —
you must specify the model order, and fit quality depends on your frequency sweep covering the poles;
read its docstring). `scipy.signal.tf2zpk`/`np.roots` are the right tools once you have coefficients —
getting from raw AC-sweep samples *to* coefficients is the part that needs care.

See `examples/temperature_corner_stability.py` for the full loop.

### Automatic order selection, and empirical Monte Carlo stability

Don't want to hand-specify the transfer function's order? `determine_transfer_function_order()` runs
**one** simulation at nominal parameter values and picks (num_order, den_order) automatically via
BIC/AIC (balancing fit quality against model complexity — plain least-squares RSS can only improve as
order increases, so *some* complexity penalty is mandatory or this would just always pick `max_order`).
That order is then held **fixed** for every subsequent sample — mixing orders across a batch would make
coefficient-wise bounds, and therefore Kharitonov, meaningless:

```python
from ltspice_mc import MonteCarloEngine, make_fitted_extractor
from ltspice_mc.visualization import plot_order_selection

engine = MonteCarloEngine("circuit.asc")
engine.add_parameter("R1", ...); engine.add_parameter("C1", ...)  # etc.

order = engine.determine_transfer_function_order("V(out)", "V(in)", max_order=6, criterion="bic")
print(order.summary())
plot_order_selection(order).savefig("order_selection.png")  # inspect before trusting it

extract_den = make_fitted_extractor("V(out)", "V(in)", order.best.num_order, order.best.den_order)
results = engine.run(n_samples=500, extract_den_fn=extract_den)   # empirical MC stability
print(results.stability_analysis().summary())                     # MC + Kharitonov, clearly labeled

corner_results = engine.run_corner_sweep(corner_values={...}, extract_den_fn=extract_den)  # same fixed order
print(corner_results.stability_analysis().summary())              # corner + Kharitonov, clearly labeled
```

Blind order selection from frequency-response data is a genuinely **harder, less reliable** problem
than knowing your circuit's topology — this is the fallback for when you don't know it, not a reason to
stop checking `order_selection.png` when it matters. `MonteCarloResults.stability_analysis()` and
`CornerSweepResult.stability_analysis()` both return the same `StabilityAnalysis` type, deliberately
kept separate from a single collapsed verdict — see `stability.py`'s module docstring for exactly what
each of the three checks (empirical MC / exhaustive corner / conservative Kharitonov) does and does not
prove. `examples/run_my_circuit.py`'s `CONFIG` block is a topology-agnostic template covering all three.

### Frequency normalization and sweep quality

`fit_transfer_function_lstsq` internally normalizes frequency (dividing by the geometric mean of your
sweep's range) before fitting and un-normalizes the result afterward — a sweep spanning many decades
makes raw `s^k` terms span many more decades still, which is most of what actually causes ill-conditioning,
and normalizing fixes it at the source rather than leaving a condition-number filter to catch it after
the fact. This is transparent to callers (verified in tests by fitting the same data with and without
normalization and checking the results agree) and dramatically improves both the reliability of automatic
order selection and the accuracy of the recovered poles on wide sweeps.

Normalization can't fix a sweep that's simply too **sparse or linearly-spaced** to resolve your circuit's
poles/zeros at all — `check_frequency_sweep()` flags this directly, and `AutoFitResult.summary()` prints
it prominently, first, before anything else, since a bad sweep can invalidate everything downstream of it.
A `.ac lin 20 0.1 10k` directive (few points, linearly spaced) is a common, otherwise-silent cause of a
nonsensical order choice — especially for anything frequency-selective, like a notch, where the interesting
behavior can fall entirely between two widely-spaced samples. `set_ac_analysis()` rewrites a netlist's
`.ac` directive in place (dense, log-spaced, by default) if you'd rather not edit it by hand.

### Circuits with op-amps (or anything else with a subcircuit)

Stability analysis works on **any** circuit LTspice can AC-simulate, active or passive, with no special
handling needed — `fit_transfer_function_lstsq`/`auto_fit_transfer_function` only look at the AC output
(`H(jω)` at your chosen nodes), never at what produced it. An op-amp's real behavior (from its actual
vendor `.lib` model) is included in every Monte Carlo sample and every corner exactly as LTspice simulates
it; `interactive_parameterize()` correctly leaves subcircuit instances (`X...` lines) untouched rather than
misinterpreting a model name as a component value. What this does **not** do is let you statistically vary
an op-amp's *own* internal characteristics (open-loop gain, GBW, offset) — a real vendor SPICE model is a
fixed, non-parameterized subcircuit, and there's no way to manufacture tunability that isn't actually in
the model.

### Analytical transfer function from the schematic (symbolic MNA) vs the empirical fit

`schematic_analysis.py` derives H(s) from the `.asc` file **alone**, with no simulator and no fitting, and
then checks it against the H(s) that `auto_fit_transfer_function()` identifies from AC data:

```python
from ltspice_mc import (parse_schematic, derive_transfer_function, compare_analytical_vs_empirical,
                        reference_ac_response, OpAmpModel)

net = parse_schematic("circuit.asc")            # wires/flags/symbols -> netlist (print(net.summary()))
tf  = derive_transfer_function(net, output="vout", input_node="vin")
print(tf.latex())                               # exact symbolic H(s), generated from the solved expression
vals = {"R1": 10e3, "R2": 10e3, "R3": 10e3, "R4": 10e3, "R5": 10e3, "C1": 10e-9, "C2": 10e-9}
print(tf.latex_numeric(vals), tf.poles(vals), tf.zeros(vals))

# freq, h = engine.simulate_nominal_ac("V(vout)", "V(vin)")      # the real LTspice sweep ...
freq = ...; h = reference_ac_response(net, freq, vals, input_node="vin")   # ... or the offline stand-in
cmp = compare_analytical_vs_empirical(tf, freq, h, values=vals, opamp="ideal")   # or OpAmpModel(2e5, 1e6)
print(cmp.summary())                            # every pole/zero paired, rel. error, stability, verdict
```

`examples/run_my_circuit.py` does this automatically (`RUN_ANALYTICAL = True`): it prints the netlist it
recovered, the symbolic and numeric H(s) and the comparison. Every figure is saved as a PNG in `results/`
(`OUTPUT_DIR`): `transfer_functions_analytical_vs_empirical.png` (the symbolic MNA equation, the same equation
at the nominal values, and the fitted empirical equation, all typeset in LaTeX), `analytical_vs_empirical.png`
(Bode + s-plane), `monte_carlo_stability_histogram.png`, `temperature_stability_profile.png`,
`monte_carlo_dashboard.png`, `kharitonov_splane.png` and `order_selection.png`.

How the netlist is recovered: nets come from union-find over wire endpoints, T-junctions, pins that land
on a wire, and same-named flags. **Pin positions are read from the symbol's own `.asy` file** (searched in
the schematic's folder, `extra_symbol_dirs`, the `LTSPICE_SYM_DIR` environment variable and the standard
LTspice `lib/sym` folders); only if that file cannot be found does it fall back to built-in offsets, and a
warning is recorded for any symbol whose built-in layout was not verified (`net.warnings`).

Scope and honesty notes:

- Supported: R, C, L, independent voltage sources (AC magnitude from `AC <mag>` in Value/Value2) and
  op-amps. Anything else raises `UnsupportedSchematicError` instead of being silently ignored.
- The op-amp is **ideal** (exact A -> infinity limit) or **single-pole** (`OpAmpModel`). A vendor macromodel
  such as the LM741 has additional internal poles and zeros, so on real LTspice data the empirical order can
  legitimately exceed the analytical one; the comparison separates roots inside the swept band from roots far
  outside it, and flags unmatched ones rather than hiding them.
- Component values missing from the schematic stay symbolic; numeric results need `values={...}` (or a
  `.param`/literal in the schematic) and name any component that is still unresolved (`MissingValuesError`).
- `reference_ac_response()` is an independent numerical solver written for offline testing. It is **not**
  LTspice: agreement with it validates the algebra and the fitter; agreement with real LTspice data is what
  validates the netlist recovery.
- `.asc` only; `sympy` is required (imported lazily, so the rest of the package does not need it).

### Fast analytical Monte Carlo (no LTspice per sample)

`analytical_monte_carlo(tf, distributions, n_samples=...)` evaluates the schematic's exact symbolic H(s) for
every random draw of the component values, fully vectorised (coefficient functions compiled with `lambdify`,
roots by batched companion-matrix eigenvalues). On the notch filter it does about 10^6 samples per second
(200 000 samples in 0.2 s, versus ~0.44 s *per sample* through LTspice). It models the schematic's linear
circuit with an ideal or single-pole op-amp, not the real macromodel, so use it for the statistics of the
passive-network tolerances and cross-check it against the LTspice Monte Carlo (`compare_margin_distributions`).

```python
from ltspice_mc import derive_transfer_function, analytical_monte_carlo, plot_analytical_monte_carlo
tf  = derive_transfer_function("circuit.asc", "vout")
res = analytical_monte_carlo(tf, distributions, n_samples=1_000_000)
print(res.summary())
plot_analytical_monte_carlo(res, save_path="results/analytical_monte_carlo.png")
```

`run_my_circuit.py` runs it automatically (`RUN_FAST_ANALYTICAL_MC`, `N_FAST_MC_SAMPLES`). The complete theory
and a function-by-function description of the code are in `docs/ltspice_mc_documentation.docx`.

### Example circuits

`examples/circuits/sallen_key_highQ.asc` is a high-Q Sallen-Key low-pass (R = 10 k, C = 10 nF, gain K = 2.955, LM741) whose
damping term changes sign for part of the tolerance range. With 5 % Gaussian tolerances the analytical model predicts about
26 % unstable samples, so a 500-sample LTspice run sees ~130 of them:

```
python examples/run_my_circuit.py examples/circuits/sallen_key_highQ.asc --out V(vout) --in V(vin) --no-temp
```

### Running `run_my_circuit.py` on your own circuit

```
python examples/run_my_circuit.py
```

The script asks which `.asc` file to analyse (type the path or drag the file into the window), shows the nodes it
found, and asks which node is the output and which the input (Enter accepts the shown default). Everything can also
be given on the command line:

```
python examples/run_my_circuit.py "C:\Users\you\Downloads\circuit.asc" --out V(vout) --in V(vin) --no-temp --samples 200
```

`--no-temp` leaves the temperature out of the Monte Carlo (the analytical model has no temperature, so use it for a
like-for-like comparison with the analytical results); `--samples` sets the LTspice Monte Carlo size.
`--opamp finite` compares against a single-pole op-amp (A0 = 2e5, GBW = 1 MHz) instead of an ideal one, which
matters for high-Q circuits. `--nominal-only` stops after the nominal fit and the analytical comparison (seconds),
useful to check the order selection before a long run. `--max-cond` changes the order-selection condition-number gate
(default 1e10). By default stability is judged from fitted poles inside the swept band only, because the data cannot
resolve a root far above the sweep; `--all-roots` counts every fitted root instead.

`analytical_at_samples(tf, mc_results.parameters)` evaluates the same H(s) at the *exact* component values an LTspice run drew, and `compare_per_sample` reports the sample-by-sample margin difference -- `run_my_circuit.py` prints this automatically, which separates model differences from random-stream noise.

## Module map

| File | Responsibility |
|---|---|
| `analytical_monte_carlo.py` | Vectorised Monte Carlo from the symbolic H(s): 10^5-10^7 samples in seconds, no LTspice |
| `param_utils.py` | Regex-based `.param` discovery/parsing — no spicelib needed, works on plain text |
| `netlist_parameterizer.py` | Auto-detects R/C/L components, prompts interactively, rewrites the netlist/schematic to be `.param`-driven |
| `distributions.py` | `Gaussian`, `Uniform`, `Tolerance`, `Custom` samplers + rejection sampling for bounds |
| `metrics.py` | RMS, mean, peak-to-peak, overshoot, settling time, gain, phase, bandwidth, phase margin |
| `relationships.py` | E-series (E6/E12/E24/E96) snapping + explicit component-to-component relationship equations |
| `optimization.py` | `CircuitOptimizer` — scipy.optimize-driven search over LTspice runs |
| `stability.py` | Transfer-function extraction (analytical + least-squares fit) and Kharitonov robust stability |
| `schematic_analysis.py` | `.asc` -> netlist, symbolic MNA H(s), reference AC solver, analytical-vs-empirical comparison |
| `runner.py` | spicelib `SimRunner`/`AscEditor`/`SpiceEditor` wrapper — the only module requiring spicelib |
| `engine.py` | `MonteCarloEngine` — sampling/sweep/corner grid → parallel runs → callback → NumPy aggregation |
| `visualization.py` | Histograms, PDF/CDF, dashboard, contour/surface plots, s-plane stability plot |

## Requirements traceability


- **Circuit-agnostic, `.param`-only**: `param_utils.discover_parameters()` never parses component
  designators; `runner.py` only ever calls `editor.set_parameters(**kwargs)`.
- **Sampling**: `Gaussian`/`Uniform`/`Tolerance`/`Custom` (the last wraps any `f(n, rng) -> array`,
  including scipy.stats distributions).
- **LTspice automation**: `spicelib.SimRunner` (current equivalent of the legacy `SimCommander`),
  `AscEditor`/`SpiceEditor.set_parameters()`, parallel execution via `parallel_sims`.
- **Output handling**: `spicelib.raw.raw_read.RawRead`, per-run callback processes and deletes
  `.raw`/`.log` immediately rather than letting them pile up.
- **Aggregation**: everything lands in NumPy arrays on `MonteCarloResults`; no intermediate files.
- **Visualization**: `plot_histogram`, `plot_pdf_cdf`, `plot_summary_dashboard`.
- **Robustness**: missing/aborted runs recorded as NaN + logged error (not a crash — see
  `engine.py`'s callback); out-of-range samples use rejection sampling with a clip fallback.

## Note on spicelib's built-in `Montecarlo` toolkit

spicelib ships a `spicelib.sim.toolkit.montecarlo.Montecarlo` helper, but it varies component
*values* via tolerances set per reference/class (`mc.set_tolerance('R', 0.01)`), which conflicts
with this spec's "no component identifiers, `.param`-only" constraint — so this framework is built
directly on the lower-level `SimRunner`/`AscEditor` primitives instead.

## Tested vs. not tested here

This sandbox has no LTspice install and no network access to install spicelib, so
`tests/test_framework.py` (38 tests, all passing) validates every piece of logic that doesn't
require an actual LTspice process: `.param` parsing, sampling statistics, rejection sampling, and
all metric math (validated against synthetic signals with known analytic answers — e.g. bandwidth
of a synthetic single-pole response, phase margin of a synthetic loop gain). The full
`MonteCarloEngine.run()` orchestration loop (sampling → callback → aggregation → error handling)
is also tested end-to-end using a fake runner, so only the `runner.py`↔spicelib boundary itself is
unverified by me — that requires your local LTspice + `pip install spicelib`.

`examples/rc_lowpass.cir` is a plain-text SPICE netlist (not a hand-drawn `.asc`), which I can
write with full confidence since it has no schematic geometry to get wrong. Point
`MonteCarloEngine` at your own `.asc` file the same way — `AscEditor` handles it identically.
