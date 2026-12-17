"""
Schematic -> exact H(s) by symbolic MNA, and the program's empirical fit of the same circuit.

    python schematic_vs_program.py circuit.asc
    python schematic_vs_program.py circuit.asc --set R1=10k --set C1=10n --opamp gbw
    python schematic_vs_program.py circuit.asc --symbol-dir "C:/Users/you/AppData/Local/LTspice/lib/sym"

With LTspice you would feed compare_analytical_vs_empirical() the AC data from your own run
(engine.simulate_nominal_ac). Here the "measured" data come from the built-in reference solver,
which is NOT LTspice, so this run checks the algebra and the fitter, not the netlist recovery.
Lives in examples/; needs numpy, matplotlib, sympy (pip install -r requirements.txt).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `ltspice_mc` imports without installing
from ltspice_mc import (OpAmpModel, compare_analytical_vs_empirical, derive_transfer_function,  # noqa: E402
                        parse_schematic, parse_spice_value, reference_ac_response)
from ltspice_mc.visualization import plot_analytical_vs_empirical  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asc")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="component value, e.g. R1=10k")
    ap.add_argument("--opamp", choices=["ideal", "gbw"], default="ideal")
    ap.add_argument("--output", default="vout")
    ap.add_argument("--input", default=None, help="input node (default: relative to the AC source)")
    ap.add_argument("--symbol-dir", action="append", default=[])
    ap.add_argument("--png", default="analytical_vs_empirical.png")
    a = ap.parse_args()

    net = parse_schematic(a.asc, extra_symbol_dirs=a.symbol_dir)
    print(net.summary(), "\n")
    values = {k: parse_spice_value(v) for k, v in (kv.split("=", 1) for kv in a.set)}
    try:               # demo defaults for anything the schematic leaves unset
        net.resolve_values(values)
    except Exception:
        for e in net.passives:
            values.setdefault(e.name, 10e3 if e.kind == "R" else 10e-9 if e.kind == "C" else 10e-3)
        print("[Note] values not set in the schematic; using demo defaults:", values, "\n")

    tf = derive_transfer_function(net, output=a.output, input_node=a.input)
    opamp = "ideal" if a.opamp == "ideal" else OpAmpModel()
    print("Exact symbolic H(s):\n ", tf.latex(opamp), "\n")
    print("Numeric H(s):\n ", tf.latex_numeric(values, opamp), "\n")

    if net.ac_directive and net.ac_directive[0] == "lin":
        _, n, f0, f1 = net.ac_directive
        freq = np.linspace(f0, f1, n)
    else:
        freq = np.logspace(0, 7, 701)
    h = reference_ac_response(net, freq, values, opamp, output=a.output, input_node=a.input)
    cmp = compare_analytical_vs_empirical(tf, freq, h, values=values, opamp=opamp)
    print(cmp.summary())
    plot_analytical_vs_empirical(cmp, save_path=a.png)
    print(f"\nSaved {a.png}")


if __name__ == "__main__":
    main()
