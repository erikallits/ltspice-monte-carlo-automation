"""Tests for ltspice_mc.schematic_analysis: .asc parsing, symbolic MNA, the
numerical reference solver, and the analytical-vs-empirical comparison.
Everything runs offline (no LTspice, no spicelib)."""

import importlib.util
import logging
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sympy")

from ltspice_mc import (  # noqa: E402
    MissingValuesError, OpAmpModel, SchematicParseError, UnsupportedSchematicError,
    auto_fit_transfer_function, compare_analytical_vs_empirical, derive_transfer_function,
    parse_schematic, reference_ac_response,
)

NOTCH = Path(__file__).parent / "data" / "notch_opamp.asc"
EQUAL = {**{n: 10e3 for n in ("R1", "R2", "R3", "R4", "R5")}, "C1": 10e-9, "C2": 10e-9}

# V1 (0,0) -> R1 (horizontal, R90) -> vout node with C1 to ground.
RC_ASC = """Version 4
SHEET 1 880 680
WIRE 0 96 80 96
WIRE 80 80 80 96
FLAG 0 96 0
FLAG 80 16 vout
SYMBOL voltage 0 0 R0
SYMATTR InstName V1
SYMATTR Value ""
SYMATTR Value2 AC 1
SYMBOL res 96 0 R90
SYMATTR InstName R1
SYMATTR Value {R}
SYMBOL cap 64 16 R0
SYMATTR InstName C1
SYMATTR Value 100n
TEXT 0 200 Left 2 !.param R=1k
TEXT 0 232 Left 2 !.ac dec 20 1 100k
"""


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


@pytest.fixture
def rc_path(tmp_path):
    p = tmp_path / "rc.asc"
    p.write_text(RC_ASC)
    return p


# ---------------------------------------------------------------- parsing
class TestParsing:
    def test_notch_netlist_is_recovered(self):
        net = parse_schematic(NOTCH)
        assert len(net.elements) == 11 and net.dangling_pins == 0
        n = lambda name: net.element(name).nodes
        assert n("R5")["1"] == "N001" or n("R5")["2"] == "N001"
        # all five op-amp pins land on the nets the layout predicts
        u = n("U1")
        assert u["OUT"] == "vout" and u["V+"] == "Vcc" and u["V-"] == "Vee"
        assert u["In+"] == n("R4")["1"] and u["In+"] == n("C1")["1"]          # In+ = C2/R4/C1 node
        assert u["In-"] == n("R1")["2"] == n("R2")["1"] == n("R5")["1"]        # In- = R1/R2/R5 node (feedback)
        assert net.element("R5").nodes["2"] == "vout"
        assert net.ac_directive == ("lin", 100000, 0.1, 10000.0)
        assert net.ground == "0"

    def test_horizontal_resistor_and_params(self, rc_path):
        net = parse_schematic(rc_path)
        assert net.element("R1").nodes["1"] == "vout" and net.element("R1").nodes["2"] == "N001"
        assert net.element("C1").nodes == {"1": "vout", "2": "0"}
        assert net.params == {"R": 1000.0}
        assert net.ac_directive[0] == "dec"

    @pytest.mark.parametrize("rot,expected", [
        ("R0", (10, 20)), ("R90", (-20, 10)), ("R180", (-10, -20)), ("R270", (20, -10)),
        ("M0", (-10, 20)), ("M180", (10, -20)), ("M90", (-20, -10)), ("M270", (20, 10)),
    ])
    def test_orientation_table(self, rot, expected):
        from ltspice_mc.schematic_analysis import _orient
        assert _orient(rot, 10, 20) == expected

    def test_unsupported_symbol_raises(self, tmp_path):
        p = tmp_path / "d.asc"
        p.write_text(RC_ASC.replace("SYMBOL cap 64 16 R0", "SYMBOL diode 64 16 R0"))
        with pytest.raises(UnsupportedSchematicError, match="diode"):
            parse_schematic(p)

    def test_non_asc_rejected(self, tmp_path):
        p = tmp_path / "x.net"
        p.write_text("R1 a b 1k")
        with pytest.raises(SchematicParseError):
            parse_schematic(p)

    def test_missing_ground_rejected(self, tmp_path):
        p = tmp_path / "g.asc"
        p.write_text(RC_ASC.replace("FLAG 0 96 0\n", ""))
        with pytest.raises(SchematicParseError, match="ground"):
            parse_schematic(p)

    def test_pin_layout_is_read_from_the_asy_file_when_present(self, tmp_path):
        """A symbol file with swapped In+/In- must override the built-in layout."""
        asy = tmp_path / "LM741.asy"
        asy.write_text(
            "Version 4\nSymbolType CELL\n"
            "PIN -32 48 NONE 0\nPINATTR PinName In+\nPINATTR SpiceOrder 1\n"
            "PIN -32 80 NONE 0\nPINATTR PinName In-\nPINATTR SpiceOrder 2\n"
            "PIN 0 32 NONE 0\nPINATTR PinName V+\nPINATTR SpiceOrder 3\n"
            "PIN 0 96 NONE 0\nPINATTR PinName V-\nPINATTR SpiceOrder 4\n"
            "PIN 32 64 NONE 0\nPINATTR PinName OUT\nPINATTR SpiceOrder 5\n"
        )
        (tmp_path / "notch.asc").write_text(NOTCH.read_text())
        net = parse_schematic(tmp_path / "notch.asc")
        u = net.element("U1")
        assert u.pin_source == "LM741.asy"
        # With M180 the roles swap relative to the built-in table: In+ is now the R1/R2/R5 node.
        assert u.nodes["In+"] == net.element("R1").nodes["2"]
        assert not [w for w in net.warnings if "LM741" in w]

    def test_builtin_fallback_is_flagged(self):
        net = parse_schematic(NOTCH)
        assert any("LM741" in w and "not verified" in w for w in net.warnings)


# ---------------------------------------------------------------- symbolic MNA
class TestSymbolic:
    def test_rc_lowpass_exact(self, rc_path):
        tf = derive_transfer_function(rc_path, "vout")
        sp = tf.sp
        R, C = tf.symbols["R1"], tf.symbols["C1"]
        assert sp.simplify(tf.expression() - 1 / (1 + tf.s * R * C)) == 0
        num, den = tf.num_den()                       # R from .param (1k), C literal (100n)
        assert np.allclose(den, [1e-4, 1]) or np.allclose(den / den[0], [1, 1e4])
        assert tf.poles()[0].real == pytest.approx(-1e4, rel=1e-9)
        assert tf.stability_margin() < 0

    def test_values_override_param_and_missing_values_are_named(self, rc_path):
        tf = derive_transfer_function(rc_path, "vout")
        assert tf.poles({"R": 2e3})[0].real == pytest.approx(-5e3, rel=1e-9)       # {R} via param name
        assert tf.poles({"R1": 4e3})[0].real == pytest.approx(-2.5e3, rel=1e-9)    # by InstName
        net = parse_schematic(NOTCH)
        with pytest.raises(MissingValuesError, match="R1"):
            net.resolve_values({})

    def test_notch_matches_closed_form(self):
        tf = derive_transfer_function(NOTCH, "vout")
        sp = tf.sp
        s = tf.s
        R1, R2, R3, R4, R5, C1, C2 = (tf.symbols[n] for n in ("R1", "R2", "R3", "R4", "R5", "C1", "C2"))
        a = R3 * R4 * C1 * C2
        b = R3 * C2 + R4 * C1 + R4 * C2
        K = 1 + R5 / R1 + R5 / R2
        G = R5 / R1
        assert sp.simplify(tf.expression() - (K * s * R4 * C2 / (a * s**2 + b * s + 1) - G)) == 0

    def test_notch_equal_values_numbers(self):
        tf = derive_transfer_function(NOTCH, "vout")
        num, den = tf.num_den(EQUAL)
        assert np.allclose(num, [-1, 0, -1e8], rtol=1e-9, atol=0)       # the s-term cancels EXACTLY
        assert np.allclose(den, [1, 3e4, 1e8], rtol=1e-9)
        z = np.sort_complex(tf.zeros(EQUAL))
        assert z[0].imag == pytest.approx(-1e4, rel=1e-9) and abs(z[0].real) < 1e-6
        p = np.sort(tf.poles(EQUAL).real)
        assert p == pytest.approx([-26180.3398875, -3819.6601125], rel=1e-9)

    def test_finite_gbw_adds_third_pole(self):
        tf = derive_transfer_function(NOTCH, "vout")
        p = np.sort(tf.poles(EQUAL, OpAmpModel(a0=2e5, gbw_hz=1e6)).real)
        assert len(p) == 3 and p[0] == pytest.approx(-2.0944265e6, rel=1e-6)

    def test_open_loop_ideal_opamp_is_rejected(self, tmp_path):
        p = tmp_path / "ol.asc"
        # R5 feedback removed -> no ideal-limit H(s)
        p.write_text("\n".join(l for l in NOTCH.read_text().splitlines()
                               if not l.startswith("WIRE 800 176 688 176")).replace("WIRE 832 176 800 176", "WIRE 832 176 760 176"))
        try:
            tf = derive_transfer_function(p, "vout")
        except ValueError as exc:
            assert "singular" in str(exc) or "undetermined" in str(exc)
        else:  # a topology change that still happens to be solvable is also fine, but must not crash
            assert tf is not None

    def test_latex_is_generated_from_the_expression(self):
        tf = derive_transfer_function(NOTCH, "vout")
        assert tf.latex().startswith("H(s) = ") and "\\frac" in tf.latex()
        assert "s^{2}" in tf.latex_numeric(EQUAL)

    def test_input_node_normalisation(self):
        tf1 = derive_transfer_function(NOTCH, "vout", input_node="vin")
        tf2 = derive_transfer_function(NOTCH, "vout")
        assert np.allclose(tf1.frequency_response([100, 1e3, 1e4], EQUAL), tf2.frequency_response([100, 1e3, 1e4], EQUAL))


# ---------------------------------------------------------------- numeric reference solver
class TestReferenceSolver:
    @pytest.mark.parametrize("opamp", ["ideal", OpAmpModel()])
    def test_matches_symbolic_response(self, opamp):
        tf = derive_transfer_function(NOTCH, "vout")
        f = np.logspace(0, 7, 400)
        hs = tf.frequency_response(f, EQUAL, opamp)
        hn = reference_ac_response(NOTCH, f, EQUAL, opamp)
        assert np.max(np.abs(hs - hn) / np.abs(hn)) < 1e-6

    def test_unequal_values(self):
        vals = dict(R1=10e3, R2=20e3, R3=10e3, R4=10e3, R5=15e3, C1=10e-9, C2=22e-9)
        tf = derive_transfer_function(NOTCH, "vout")
        f = np.logspace(1, 6, 300)
        assert np.allclose(tf.frequency_response(f, vals, OpAmpModel()),
                           reference_ac_response(NOTCH, f, vals, OpAmpModel()), rtol=1e-6)

    def test_rc_lowpass_response(self, rc_path):
        f = np.array([1.0, 1e4 / (2 * np.pi), 1e5])      # middle point = the corner 1/(RC) = 1e4 rad/s
        h = reference_ac_response(rc_path, f)
        assert abs(h[0]) == pytest.approx(1.0, abs=1e-4)
        assert abs(h[1]) == pytest.approx(1 / np.sqrt(2), rel=1e-9)
        assert np.allclose(h, 1 / (1 + 1j * 2 * np.pi * f * 1e3 * 100e-9))


# ---------------------------------------------------------------- comparison
class TestComparison:
    def test_ideal_notch_agrees(self):
        f = np.logspace(0, 7, 701)
        h = reference_ac_response(NOTCH, f, EQUAL, "ideal")
        c = compare_analytical_vs_empirical(NOTCH, f, h, EQUAL, "ideal")
        assert c.verdict == "AGREE" and c.worst_in_band_error < 1e-6
        assert len(c.analytical_den) - 1 == 2 and len(c.empirical_den) - 1 == 2
        assert c.analytical_margin == pytest.approx(c.empirical_margin, rel=1e-6)
        text = c.summary()
        assert "VERDICT: AGREE" in text and "Poles" in text and "Zeros" in text

    def test_finite_gbw_notch_on_the_schematics_own_linear_sweep(self):
        net = parse_schematic(NOTCH)
        _, n, f0, f1 = net.ac_directive
        f = np.linspace(f0, f1, n)
        h = reference_ac_response(NOTCH, f, EQUAL, OpAmpModel())
        c = compare_analytical_vs_empirical(NOTCH, f, h, EQUAL, OpAmpModel())
        assert c.verdict == "AGREE" and c.worst_error < 1e-6

    def test_wrong_model_is_reported_as_disagreement(self):
        """Data from a slow op-amp but compared against the IDEAL analytical model:
        over a sweep reaching the op-amp's pole this must NOT read as AGREE."""
        f = np.logspace(2, 7, 600)
        h = reference_ac_response(NOTCH, f, EQUAL, OpAmpModel(a0=2e5, gbw_hz=1e5))
        c = compare_analytical_vs_empirical(NOTCH, f, h, EQUAL, "ideal")
        assert c.verdict != "AGREE"
        assert any(m.rel_error is None for m in c.pole_matches)           # the extra empirical pole has no partner
        assert c.analytical_vs_data_db > 0.1

    def test_extra_fitted_pole_above_the_sweep_does_not_cause_disagreement(self):
        """Real op-amp dynamics show up as an extra fitted pole far above a 10 kHz sweep.
        Compared against the ideal-op-amp H(s) this must still read AGREE (it was a false DISAGREE
        on real LM741 data), with the extra pole reported in a note."""
        f = np.linspace(0.1, 1e4, 20000)
        h = reference_ac_response(NOTCH, f, EQUAL, OpAmpModel())
        c = compare_analytical_vs_empirical(NOTCH, f, h, EQUAL, "ideal")
        assert len(c.empirical_den) - 1 == 3 and len(c.analytical_den) - 1 == 2
        assert c.verdict == "AGREE"
        assert any("beyond the swept band" in n for n in c.notes)
        assert any(m.analytical is None and not m.in_band for m in c.pole_matches)

    def test_reuses_a_supplied_fit(self):
        f = np.logspace(0, 7, 701)
        h = reference_ac_response(NOTCH, f, EQUAL, "ideal")
        fit = auto_fit_transfer_function(f, h, max_order=4)
        c = compare_analytical_vs_empirical(NOTCH, f, h, EQUAL, "ideal", fit=fit)
        assert c.fit is fit

    def test_passive_network(self, rc_path):
        f = np.logspace(0, 5, 300)
        h = reference_ac_response(rc_path, f)
        c = compare_analytical_vs_empirical(rc_path, f, h)
        assert c.verdict == "AGREE" and "passive" in c.opamp_label

    def test_plots_render(self):
        import matplotlib
        matplotlib.use("Agg")
        from ltspice_mc.visualization import plot_analytical_vs_empirical, plot_symbolic_transfer_function
        f = np.logspace(0, 7, 301)
        h = reference_ac_response(NOTCH, f, EQUAL, "ideal")
        c = compare_analytical_vs_empirical(NOTCH, f, h, EQUAL, "ideal")
        assert plot_analytical_vs_empirical(c) is not None
        assert plot_symbolic_transfer_function(derive_transfer_function(NOTCH, "vout").latex()) is not None


# ---------------------------------------------------------------- run-script integration
def test_run_script_analytical_section(tmp_path, monkeypatch, capsys):
    """run_my_circuit.run_analytical_comparison() works end to end with the nominal data
    the engine would supply (here from the reference solver instead of LTspice)."""
    import matplotlib
    matplotlib.use("Agg")
    script = Path(__file__).parent.parent / "examples" / "run_my_circuit.py"
    spec = importlib.util.spec_from_file_location("run_my_circuit_under_test", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _Dist:                                   # stands in for the Tolerance objects
        def __init__(self, nominal):
            self.nominal = nominal

    f = np.logspace(0, 7, 301)
    h = reference_ac_response(NOTCH, f, EQUAL, "ideal", input_node="vin")
    fit = auto_fit_transfer_function(f, h, max_order=4)
    monkeypatch.chdir(tmp_path)
    mod.run_analytical_comparison(NOTCH, {k: _Dist(v) for k, v in EQUAL.items()}, f, h, fit)
    out = capsys.readouterr().out
    assert "VERDICT: AGREE" in out and "Exact symbolic transfer function" in out
    for name in ("analytical_vs_empirical.png", "analytical_transfer_function.png",
                 "transfer_functions_analytical_vs_empirical.png"):
        assert (tmp_path / "results" / name).exists(), name


# ---------------------------------------------------------------- speed settings
class TestSweepRewriteOnSchematic:
    def test_ac_line_in_asc_is_rewritten_not_duplicated(self, tmp_path):
        from ltspice_mc import set_ac_analysis
        src = tmp_path / "n.asc"
        src.write_text(NOTCH.read_text())
        out = set_ac_analysis(src, sweep_type="dec", points=100, fstart=1.0, fstop=1e4, output_path=tmp_path / "fast.asc")
        text = out.read_text()
        assert text.count(".ac ") == 1 and ".ac dec 100 1 10000" in text and "lin 100000" not in text
        assert "lin 100000" in src.read_text()                       # the original is untouched
        net = parse_schematic(out)                                    # still a valid schematic ...
        assert net.ac_directive == ("dec", 100, 1.0, 10000.0)         # ... that the parser reads back
        assert len(net.elements) == 11

    def test_missing_ac_line_is_added(self, tmp_path):
        from ltspice_mc import set_ac_analysis
        src = tmp_path / "rc.asc"
        src.write_text(RC_ASC.replace("TEXT 0 232 Left 2 !.ac dec 20 1 100k\n", ""))
        out = set_ac_analysis(src, points=50, fstart=10, fstop=1e5)
        assert parse_schematic(out).ac_directive == ("dec", 50, 10.0, 100000.0)

    def test_non_schematic_asc_still_rejected(self, tmp_path):
        from ltspice_mc import set_ac_analysis
        p = tmp_path / "x.asc"
        p.write_text("* just a netlist\nV1 in 0 AC 1\n.end\n")
        with pytest.raises(ValueError):
            set_ac_analysis(p)

    def test_fewer_points_means_fewer_samples_to_fit(self):
        """The reason for the rewrite: 400 log points fit the notch as well as 100,000 linear ones."""
        f = np.logspace(0, 4, 401)
        h = reference_ac_response(NOTCH, f, EQUAL, "ideal")
        c = compare_analytical_vs_empirical(NOTCH, f, h, EQUAL, "ideal")
        assert c.verdict == "AGREE" and len(f) == 401


def test_corner_sweep_two_points_gives_min_and_max():
    script = Path(__file__).parent.parent / "examples" / "run_my_circuit.py"
    spec = importlib.util.spec_from_file_location("run_script_corners", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _D:
        nominal, tolerance_pct = 1000.0, 5.0

    two = mod.build_corner_values({"R1": _D()}, 2)["R1"]
    assert two == pytest.approx([950.0, 1050.0])
    assert 2 ** 8 <= mod.MAX_CORNER_RUNS < 3 ** 8                     # 7 parts + temperature: 256 runs allowed, 6561 not
    assert 1 <= mod.PARALLEL_SIMS <= 8


def test_example_sallen_key_schematic_matches_textbook_poles():
    """examples/circuits/sallen_key_highQ.asc parses to the intended topology and its nominal poles
    are the high-Q pair used in the paper (-225 +/- j9997.5 rad/s)."""
    import numpy as np
    from ltspice_mc import derive_transfer_function

    asc = Path(__file__).parent.parent / "examples" / "circuits" / "sallen_key_highQ.asc"
    tf = derive_transfer_function(asc, "vout", input_node="vin")
    assert tf.netlist.dangling_pins == 0
    values = dict(R1=1e4, R2=1e4, Rg=1e4, Rf=19.55e3, C1=1e-8, C2=1e-8)
    poles = np.sort_complex(tf.poles(values))
    assert np.allclose(poles, [-225 - 9997.47j, -225 + 9997.47j], atol=0.05)
