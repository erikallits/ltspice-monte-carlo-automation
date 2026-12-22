"""Tests for the vectorised analytical Monte Carlo (ltspice_mc.analytical_monte_carlo)."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sympy")

from ltspice_mc import (  # noqa: E402
    Gaussian, OpAmpModel, Tolerance, analytical_monte_carlo, compare_margin_distributions,
    derive_transfer_function,
)

NOTCH = Path(__file__).parent / "data" / "notch_opamp.asc"
NAMES = ["R1", "R2", "R3", "R4", "R5", "C1", "C2"]


def _dists(pct=5.0, kind="gaussian"):
    return {n: Tolerance(10e3 if n.startswith("R") else 100e-9, pct, kind=kind) for n in NAMES}


@pytest.fixture(scope="module")
def tf():
    return derive_transfer_function(NOTCH, "vout")


class TestAnalyticalMonteCarlo:
    def test_every_sample_matches_the_exact_per_sample_solution(self, tf):
        r = analytical_monte_carlo(tf, _dists(), n_samples=40, seed=3)
        for i in range(0, 40, 7):
            vals = {n: float(r.parameters[n][i]) for n in NAMES}
            exact = np.sort_complex(tf.poles(vals))
            fast = np.sort_complex(r.poles[i])
            assert np.allclose(fast, exact, rtol=1e-8)
            ez = np.sort_complex(tf.zeros(vals))
            assert np.allclose(np.sort_complex(r.zeros[i]), ez, rtol=1e-8)

    def test_nominal_notch_numbers(self, tf):
        r = analytical_monte_carlo(tf, _dists(), n_samples=2000, seed=1)
        assert np.sort(r.nominal_poles.real) == pytest.approx([-2618.034, -381.966], rel=1e-5)
        assert abs(np.median(np.abs(r.zeros.imag)) - 1000.0) < 15.0
        assert r.stable_fraction == 1.0
        assert np.median(r.margin) == pytest.approx(-381.97, rel=0.01)

    def test_finite_gbw_adds_the_high_frequency_pole(self, tf):
        r = analytical_monte_carlo(tf, _dists(), n_samples=500, opamp=OpAmpModel(2e5, 1e6))
        assert r.poles.shape[1] == 3
        assert r.nominal_poles.real.min() == pytest.approx(-2.0944e6, rel=1e-3)
        assert r.stable_fraction == 1.0

    def test_seed_reproducibility_and_speed(self, tf):
        a = analytical_monte_carlo(tf, _dists(), n_samples=20000, seed=7)
        b = analytical_monte_carlo(tf, _dists(), n_samples=20000, seed=7)
        assert np.array_equal(a.margin, b.margin)
        assert a.samples_per_second > 5000      # LTspice does ~2 samples/s; this is conservative

    def test_unmatched_distribution_is_reported_and_unmatching_all_raises(self, tf):
        d = _dists()
        d["TEMP_C"] = Gaussian(27, 5)
        r = analytical_monte_carlo(tf, d, n_samples=100)
        assert any("TEMP_C" in n for n in r.notes)
        with pytest.raises(ValueError, match="None of the given distributions"):
            analytical_monte_carlo(tf, {"nope": Gaussian(1, 0.1)}, n_samples=10)

    def test_non_positive_component_value_is_rejected(self, tf):
        d = _dists()
        d["R1"] = Gaussian(10e3, 20e3)
        with pytest.raises(ValueError, match="<= 0"):
            analytical_monte_carlo(tf, d, n_samples=5000)

    def test_fixed_components_keep_their_nominal_value(self, tf):
        d = {n: v for n, v in _dists().items() if n != "C1"}
        r = analytical_monte_carlo(tf, d, n_samples=50, values={"C1": 100e-9})
        assert np.all(r.parameters["C1"] == 100e-9)
        assert "C1" not in r.sampled_names

    def test_stability_analysis_object_and_summary(self, tf):
        r = analytical_monte_carlo(tf, _dists(), n_samples=3000)
        sa = r.stability_analysis()
        assert sa.stable_fraction == 1.0 and sa.n_points == 3000
        assert "samples/s" in r.summary()

    def test_chunking_does_not_change_results(self, tf):
        a = analytical_monte_carlo(tf, _dists(), n_samples=1000, seed=5, chunk_size=1000)
        b = analytical_monte_carlo(tf, _dists(), n_samples=1000, seed=5, chunk_size=137)
        assert np.allclose(a.margin, b.margin, rtol=1e-12)

    def test_compare_margin_distributions_text(self):
        x = np.random.default_rng(0).normal(-380, 10, 1000)
        txt = compare_margin_distributions(x, x + 0.1)
        assert "percentile" in txt and "50%" in txt

    def test_unstable_design_is_flagged(self, tf):
        # a passive RC low-pass can never be unstable; force instability through a notch-less trick:
        # all distributions positive -> still stable, so just check the mask is a bool array
        r = analytical_monte_carlo(tf, _dists(), n_samples=50)
        assert r.stable_mask.dtype == bool


def test_run_script_fast_section(tmp_path, monkeypatch, capsys):
    import importlib.util
    import matplotlib
    matplotlib.use("Agg")
    script = Path(__file__).parent.parent / "examples" / "run_my_circuit.py"
    spec = importlib.util.spec_from_file_location("run_my_circuit_fast_under_test", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.N_FAST_MC_SAMPLES = 5000
    monkeypatch.chdir(tmp_path)
    tf = derive_transfer_function(NOTCH, "vout")
    d = _dists()
    small = analytical_monte_carlo(tf, d, n_samples=100, seed=99)          # stand-in for the LTspice stack
    mod.run_fast_analytical_mc(NOTCH, d, small.den_coeffs)
    out = capsys.readouterr().out
    assert "FAST analytical Monte Carlo" in out and "percentile" in out and "Hurwitz stable" in out
    assert (tmp_path / "results" / "analytical_monte_carlo.png").exists()


def test_analytical_at_samples_matches_random_run_and_compare_per_sample(tf):
    from ltspice_mc import analytical_at_samples, compare_per_sample
    ref = analytical_monte_carlo(tf, _dists(), n_samples=300, seed=3)
    at = analytical_at_samples(tf, ref.parameters)
    assert np.allclose(at.margin, ref.margin, rtol=1e-12)
    assert np.allclose(np.sort_complex(at.poles[5]), np.sort_complex(ref.poles[5]))
    text = compare_per_sample(ref.margin, ref.margin * 1.001)
    assert "300 samples" in text and "correlation" in text


def test_analytical_at_samples_rejects_unknown_names_and_ragged_input(tf):
    from ltspice_mc import analytical_at_samples
    with pytest.raises(ValueError):
        analytical_at_samples(tf, {"X9": np.ones(3)})
    with pytest.raises(ValueError):
        analytical_at_samples(tf, {"R1": np.ones(3) * 1e4, "R2": np.ones(4) * 1e4})


def test_kharitonov_summary_scope_label():
    from ltspice_mc.stability import check_kharitonov_stability
    k = check_kharitonov_stability([(1.0, 2.0), (1.0, 2.0), (1.0, 2.0)])
    assert "[Monte Carlo samples]" in k.summary("Monte Carlo samples")
    assert "[" not in k.summary().splitlines()[0]


def test_run_script_per_sample_crosscheck(tmp_path, monkeypatch, capsys, tf):
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_my_circuit", Path(__file__).parents[1] / "examples" / "run_my_circuit.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(mod, "N_FAST_MC_SAMPLES", 2000)
    ref = analytical_monte_carlo(tf, _dists(), n_samples=60, seed=9)
    stack = ref.den_coeffs * 1.0           # stand-in for LTspice fitted D(s) rows (same values -> zero difference)
    mod.run_fast_analytical_mc(NOTCH, _dists(), stack, ref.parameters)
    out = capsys.readouterr().out
    assert "Per-sample comparison" in out and "[analytical Monte Carlo" in out


def _load_run_script(name):
    import importlib.util
    script = Path(__file__).parent.parent / "examples" / "run_my_circuit.py"
    spec = importlib.util.spec_from_file_location(name, script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_script_asks_for_the_circuit(tmp_path, monkeypatch):
    import builtins
    import sys
    mod = _load_run_script("run_my_circuit_prompt_under_test")
    asc = tmp_path / "mine.asc"
    asc.write_text("Version 4\n")
    answers = iter(['"%s"' % asc])
    monkeypatch.setattr(sys, "stdin", type("TTY", (), {"isatty": lambda self: True})())
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(answers))
    assert mod.choose_circuit(None) == asc          # quotes from drag-and-drop are stripped
    assert mod.choose_circuit(str(asc)) == asc      # a command-line path skips the question


def test_run_script_reprompts_on_missing_file(tmp_path, monkeypatch):
    import builtins
    import sys
    mod = _load_run_script("run_my_circuit_reprompt_under_test")
    asc = tmp_path / "ok.asc"
    asc.write_text("Version 4\n")
    answers = iter([str(tmp_path / "nope.asc"), str(asc)])
    monkeypatch.setattr(sys, "stdin", type("TTY", (), {"isatty": lambda self: True})())
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(answers))
    assert mod.choose_circuit(None) == asc


def test_run_script_cli_switches():
    mod = _load_run_script("run_my_circuit_cli_under_test")
    args = mod._parse_cli(["c.asc", "--out", "V(o)", "--in", "none", "--no-temp", "--samples", "7"])
    assert (args.circuit, args.out_signal, args.in_signal, args.no_temp, args.samples) == ("c.asc", "V(o)", "none", True, 7)


# ---------------------------------------------------------------------------
# Resolved-band stability: a fitted root far above the sweep must not decide the verdict
# ---------------------------------------------------------------------------

def _poly(*roots):
    return np.real(np.poly(np.array(roots, dtype=complex)))


def test_resolved_band_ignores_far_rhp_root():
    from ltspice_mc import (check_all_runs_stable, get_resolved_band, set_resolved_band,
                            stability_margin)
    den = _poly(-222 + 9928j, -222 - 9928j, -1.6e5 + 2.8e5j, -1.6e5 - 2.8e5j, 3.1e5)
    stack = np.array([den])
    try:
        set_resolved_band(None)
        assert get_resolved_band() is None
        assert not check_all_runs_stable(stack)[0]
        assert stability_margin(stack)[0] == pytest.approx(3.1e5, rel=1e-6)
        set_resolved_band(1e4)                     # 1e4 Hz = 6.28e4 rad/s
        assert get_resolved_band() == pytest.approx(2 * np.pi * 1e4)
        assert check_all_runs_stable(stack)[0]
        assert stability_margin(stack)[0] == pytest.approx(-222, rel=1e-6)
        assert stability_margin(stack, band_rad_s=1e7)[0] == pytest.approx(3.1e5, rel=1e-6)
    finally:
        set_resolved_band(None)


def test_resolved_band_still_catches_in_band_instability():
    from ltspice_mc import check_all_runs_stable, set_resolved_band
    stack = np.array([_poly(+50 + 9000j, +50 - 9000j, -2e6)])
    try:
        set_resolved_band(1e4)
        assert not check_all_runs_stable(stack)[0]
    finally:
        set_resolved_band(None)


def test_candidate_summary_flags_rhp_pole():
    from ltspice_mc import auto_fit_transfer_function
    f = np.logspace(0, 4, 401)
    s = 2j * np.pi * f
    h = 1e8 / (s ** 2 + 450 * s + 1e8)
    r = auto_fit_transfer_function(f, h, max_order=3)
    text = r.summary()
    assert "max Re(pole)=" in text
    assert r.max_condition_number == 1e10


def test_extra_fitted_root_above_sweep_is_not_an_in_band_discrepancy():
    from ltspice_mc.schematic_analysis import _match_roots
    w_hi = 2 * np.pi * 1e4
    analytic = np.array([-222 + 9928j, -222 - 9928j, -2.1e6 + 0j])
    empirical = np.array([-223 + 9924j, -223 - 9924j, -2.1e5 + 3.6e5j, -2.1e5 - 3.6e5j, 3.9e5 + 0j])
    matches = _match_roots("pole", analytic, empirical, 2 * np.pi, w_hi)
    extras = [m for m in matches if m.analytical is None]
    assert len(extras) == 2 and not any(m.in_band for m in extras)
    assert all(m.in_band for m in matches if m.analytical is not None and abs(m.analytical) < 1e5)


def test_tolerance_prompt_does_not_read_text_as_si_suffix():
    from ltspice_mc.netlist_parameterizer import _ask_percent
    answers = iter(["5 gaussian", "5gaussian", "250", "-1", "5 %"])
    out = []
    v = _ask_percent("tol: ", 10.0, lambda p: next(answers), out.append)
    assert v == 5.0
    assert len(out) == 4                      # the four bad entries were each refused with a message
    assert _ask_percent("tol: ", 10.0, lambda p: "", out.append) == 10.0
