r"""
check_ltspice.py -- find out WHICH stage fails when a run hangs or produces nothing.

    python examples/check_ltspice.py                    # tests LTspice with a tiny known-good circuit
    python examples/check_ltspice.py path\to\circuit.asc  # ...and then your schematic

Stages, each with a hard time limit so nothing can hang:
  1. spicelib is installed, and it can see the LTspice executable
  2. LTspice runs a tiny RC netlist and writes a .raw file
  3. (optional) your schematic: structure read, analysis directive present, then a real run
If stage 2 passes and stage 3 does not, the problem is in your schematic, not the installation.
"""
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

TIMEOUT_S = 90

TINY_NETLIST = """* tiny RC low-pass for check_ltspice.py
V1 in 0 AC 1
R1 in out 1k
C1 out 0 100n
.ac dec 20 1 100k
.end
"""


def tail(path, n=12):
    if not path or not Path(path).exists():
        return "(no log file)"
    raw = Path(path).read_bytes()
    text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8", errors="replace")
    return "\n".join("      " + line for line in text.strip().splitlines()[-n:])


def run_one(label, editor_factory):
    from spicelib import SimRunner
    from spicelib.simulators.ltspice_simulator import LTspice

    out = Path(tempfile.mkdtemp(prefix="ltspice_check_"))
    runner = SimRunner(simulator=LTspice, output_folder=str(out), timeout=TIMEOUT_S)
    result = {}
    t0 = time.time()
    runner.run(editor_factory(out), callback=lambda raw, log: result.update(raw=raw, log=log), callback_on_error=True)
    finished = runner.wait_completion(timeout=TIMEOUT_S, abort_all_on_timeout=True)
    dt = time.time() - t0
    raw, log = result.get("raw"), result.get("log")
    if raw and Path(raw).exists():
        print(f"  PASS  {label}: finished in {dt:.1f} s, wrote {Path(raw).name}")
        return True
    stuck = (not finished) and dt >= TIMEOUT_S - 1
    print(f"  FAIL  {label}: {'STUCK -- stopped after ' + str(TIMEOUT_S) + ' s' if stuck else 'LTspice ended without a .raw file'} (run files: {out})")
    print("    log tail:\n" + tail(log))
    return False


def main():
    print("Stage 1: spicelib and LTspice")
    try:
        from spicelib.simulators.ltspice_simulator import LTspice
    except ImportError:
        print("  FAIL  spicelib is not installed:  pip install spicelib")
        return 1
    print(f"  spicelib {metadata.version('spicelib')}")
    print(f"  LTspice executable spicelib will use: {LTspice.spice_exe}")
    if not LTspice.is_available():
        print("  FAIL  spicelib cannot find LTspice. Install it, or set LTSPICE_EXE / pass ltspice_exe= "
              "(typical: C:\\Users\\<you>\\AppData\\Local\\Programs\\ADI\\LTspice\\LTspice.exe).")
        return 1
    print("  PASS  LTspice found")

    print("\nStage 2: LTspice on a tiny known-good circuit")
    from spicelib import SpiceEditor

    def tiny(out):
        p = out / "tiny_rc.cir"
        p.write_text(TINY_NETLIST)
        return SpiceEditor(str(p))

    if not run_one("tiny RC netlist", tiny):
        print("\n  -> The installation, not your schematic, is the problem. Close every LTspice window, end any "
              "LTspice.exe in Task Manager, and run this again.")
        return 2

    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        print(f"\nStage 3: your schematic {path}")
        if not path.exists():
            print("  FAIL  file not found")
            return 3
        if path.suffix.lower() == ".asc":
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from ltspice_mc import parse_schematic
            try:
                net = parse_schematic(path)
                print(f"  structure: {len(net.elements)} elements, nodes {net.nodes + [net.ground]}")
                print(f"  analysis directive: {net.ac_directive if net.ac_directive else 'NONE -- add an .ac line in LTspice'}")
            except Exception as exc:  # noqa: BLE001
                print(f"  WARNING  could not read structure: {exc}")
            from spicelib import AscEditor

            def with_demo_values(out):
                """A schematic whose R/C parts have no value cannot be simulated as-is ('Undefined model R').
                run_my_circuit.py asks you for the values; here we fill in 10k / 10n just for this test."""
                ed = AscEditor(str(path))
                filled = []
                for e in net.passives:
                    if not (e.value_text or "").strip().strip('"'):
                        try:
                            ed.set_component_value(e.name, "10k" if e.kind == "R" else "10n" if e.kind == "C" else "10m")
                            filled.append(e.name)
                        except Exception as exc:  # noqa: BLE001
                            print(f"  WARNING  could not set a demo value for {e.name}: {exc}")
                if filled:
                    print(f"  note: no values in the schematic for {', '.join(filled)}; using 10k / 10n for this test only")
                return ed

            ok = run_one("your schematic", with_demo_values)
        else:
            ok = run_one("your netlist", lambda out: SpiceEditor(str(path)))
        return 0 if ok else 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
