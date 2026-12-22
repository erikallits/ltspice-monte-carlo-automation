"""
schematic_analysis.py
----------------------
Derives a circuit's transfer function H(s) from its LTspice schematic ALONE,
by symbolic modified nodal analysis (MNA), and compares it with the
EMPIRICAL transfer function that stability.auto_fit_transfer_function()
identifies from simulated (or measured) AC data.

Why two routes to the same H(s)?
    analytical : schematic -> netlist -> MNA matrix -> exact rational H(s)
                 (no simulator, no sweep, no fitting; component values are
                 symbols until you supply them)
    empirical  : AC sweep data -> Levy least squares + AIC/BIC order
                 selection -> fitted H(s)   (stability.py)
Agreement between the two is the strongest check this library can give that
(a) the schematic was understood correctly, and (b) the automatic order
selection / fit did not invent or miss dynamics. Disagreement is itself
informative: it localises a wrong op-amp model, a mis-read pin, a sweep that
is too narrow, or a pole/zero the data simply cannot resolve.

Pipeline
--------
1. parse_schematic(path)            .asc -> SchematicNetlist
     * WIRE/FLAG/SYMBOL/SYMATTR/TEXT lines are read; nets are built by
       union-find over wire endpoints, T-junctions, pins on wires, and
       same-named flags.
     * Pin positions come from the symbol's own .asy file when it can be
       found (LTspice's lib/sym folders, the schematic's folder, or
       extra_symbol_dirs) -- NOT from guesses -- and fall back to built-in
       offsets for the standard res/cap/voltage/op-amp symbols otherwise
       (a warning is recorded in netlist.warnings when that happens for a
       symbol whose layout was not verified).
2. derive_transfer_function(net)    netlist -> SymbolicTransferFunction
     * Resistors, capacitors, inductors, independent voltage sources
       (AC magnitude from "AC <mag>" in Value/Value2) and op-amps.
     * Op-amp: ideal (V+ = V-, "nullator/norator", exact limit A -> infinity)
       or a single-pole model A(s) = A0 / (1 + s/wp) from OpAmpModel.
       Supply pins are ignored (AC ground), as in any small-signal analysis.
     * Linear solve in SymPy; H(s) kept as an exact rational expression.
3. compare_analytical_vs_empirical(...)   matches every analytic pole/zero
     to the fitted one and compares frequency responses.

What this does NOT do (stated plainly)
--------------------------------------
* Only linear circuits built from R, C, L, voltage sources and op-amps.
  Diodes, transistors, switches, behavioural sources raise
  UnsupportedSchematicError rather than being silently ignored.
* The op-amp is an IDEAL or SINGLE-POLE model. A vendor macromodel (LM741,
  etc.) has more internal poles/zeros; the empirical fit of such a model can
  legitimately have a different, higher order. The comparison reports roots
  inside the swept band separately from those far outside it for this reason.
* Only .asc schematics are parsed (not plain .cir/.net netlists).
* reference_ac_response() is an independent numerical MNA solver written for
  this module; it is a stand-in for LTspice for offline testing, NOT LTspice.
  Symbolic-vs-reference agreement validates the algebra only; agreement with
  real LTspice data is what validates the netlist recovery.

sympy is imported lazily, so the rest of the package works without it.
"""

from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .param_utils import parse_spice_value
from .stability import AutoFitResult, auto_fit_transfer_function, transfer_function_to_latex

_logger = logging.getLogger("ltspice_mc.schematic_analysis")

Point = Tuple[int, int]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class SchematicParseError(ValueError):
    """The schematic could not be turned into a netlist."""


class UnsupportedSchematicError(SchematicParseError):
    """The schematic contains something outside the supported linear subset."""


class MissingValuesError(ValueError):
    """Component values needed for a numeric result were not supplied."""


def _sympy():
    try:
        import sympy as sp
    except ImportError as exc:  # pragma: no cover - exercised only without sympy
        raise ImportError(
            "sympy is required for symbolic schematic analysis. Install it with:\n"
            "    pip install sympy"
        ) from exc
    return sp


# ---------------------------------------------------------------------------
# Symbol pin tables
# ---------------------------------------------------------------------------

_ROLES = {
    "R": ("1", "2"),
    "C": ("1", "2"),
    "L": ("1", "2"),
    "V": ("+", "-"),
    "OPAMP": ("In+", "In-", "V+", "V-", "OUT"),
}

# LTspice standard op-amp symbols (opamp, opamp2, LT1360, ...) all use this
# layout in the R0 orientation. Checked against opamp2.asy and LT1360.asy.
_STD_OPAMP = [("In+", -32, 80), ("In-", -32, 48), ("V+", 0, 32), ("V-", 0, 96), ("OUT", 32, 64)]

# (kind, pins, layout_verified)
_BUILTIN_SYMBOLS: Dict[str, Tuple[str, List[Tuple[str, int, int]], bool]] = {
    "res": ("R", [("1", 16, 16), ("2", 16, 96)], True),
    "res2": ("R", [("1", 16, 16), ("2", 16, 96)], False),
    "cap": ("C", [("1", 16, 0), ("2", 16, 64)], True),
    "polcap": ("C", [("1", 16, 0), ("2", 16, 64)], False),
    "ind": ("L", [("1", 16, 16), ("2", 16, 96)], False),
    "ind2": ("L", [("1", 16, 16), ("2", 16, 96)], False),
    "voltage": ("V", [("+", 0, 16), ("-", 0, 96)], True),
    "opamp": ("OPAMP", _STD_OPAMP, True),
    "opamp2": ("OPAMP", _STD_OPAMP, True),
    "lt1360": ("OPAMP", _STD_OPAMP, True),
    "lm741": ("OPAMP", _STD_OPAMP, False),   # assumed to share the standard layout
}

# Symbols that are electrically irrelevant to an AC analysis.
_IGNORABLE = {"gnd", "0", "cap_placeholder"}

_UNSUPPORTED_HINT = (
    "Only linear R/C/L, independent voltage sources and op-amps are supported. "
    "Nonlinear or other devices need an operating-point linearisation, which this module does not do."
)


def _orient(rot: str, dx: int, dy: int) -> Point:
    """LTspice orientation code -> transformed pin offset.
    Mirrors (M*) are a flip of x applied BEFORE the rotation; M180 was verified
    against a real schematic, M90/M270 follow from the same composition."""
    table = {
        "R0": (dx, dy),
        "R90": (-dy, dx),
        "R180": (-dx, -dy),
        "R270": (dy, -dx),
        "M0": (-dx, dy),
        "M90": (-dy, -dx),
        "M180": (dx, -dy),
        "M270": (dy, dx),
    }
    if rot not in table:
        raise SchematicParseError(f"Unknown orientation code '{rot}'")
    return table[rot]


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or (len(raw) > 4 and raw[1:2] == b"\x00" and raw[3:4] == b"\x00"):
        return raw.decode("utf-16", errors="replace")
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def default_symbol_dirs(
    schematic_dir: Optional[Path] = None, extra: Optional[Sequence[Union[str, Path]]] = None
) -> List[Path]:
    """Folders searched (in order) for a symbol's .asy file."""
    dirs: List[Path] = [Path(p) for p in (extra or [])]
    if schematic_dir is not None:
        dirs.append(Path(schematic_dir))
    for p in os.environ.get("LTSPICE_SYM_DIR", "").split(os.pathsep):
        if p:
            dirs.append(Path(p))
    home = Path.home()
    local = os.environ.get("LOCALAPPDATA")
    candidates = []
    if local:
        candidates.append(Path(local) / "LTspice" / "lib" / "sym")
    for pf in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
        if pf:
            candidates += [Path(pf) / "LTC" / "LTspiceXVII" / "lib" / "sym",
                           Path(pf) / "ADI" / "LTspice" / "lib" / "sym",
                           Path(pf) / "LTspice" / "lib" / "sym"]
    candidates += [
        home / "Documents" / "LTspiceXVII" / "lib" / "sym",
        home / "Documents" / "LTspice" / "lib" / "sym",
        home / "AppData" / "Local" / "LTspice" / "lib" / "sym",
        home / "Library" / "Application Support" / "LTspice" / "lib" / "sym",
    ]
    dirs += candidates
    seen, out = set(), []
    for d in dirs:
        if str(d) not in seen:
            seen.add(str(d))
            out.append(d)
    return out


def find_symbol_file(symbol: str, search_dirs: Sequence[Path]) -> Optional[Path]:
    """Locate <symbol>.asy: first by its (possibly sub-foldered) relative path,
    then by a recursive search for the bare file name."""
    rel = Path(symbol.replace("\\", "/") + ".asy")
    for d in search_dirs:
        try:
            if not d.is_dir():
                continue
            if (d / rel).is_file():
                return d / rel
        except OSError:
            continue
    for d in search_dirs:
        try:
            if d.is_dir():
                for hit in d.rglob(rel.name):
                    return hit
        except OSError:
            continue
    return None


def _parse_asy_pins(path: Path) -> List[Dict[str, Any]]:
    pins: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    for line in _read_text(path).splitlines():
        line = line.strip()
        m = re.match(r"PIN\s+(-?\d+)\s+(-?\d+)\b", line)
        if m:
            cur = {"x": int(m.group(1)), "y": int(m.group(2)), "name": None, "order": None}
            pins.append(cur)
            continue
        m = re.match(r"PINATTR\s+(\w+)\s+(.*)$", line)
        if m and cur is not None:
            key, val = m.group(1), m.group(2).strip()
            if key == "PinName":
                cur["name"] = val
            elif key == "SpiceOrder":
                try:
                    cur["order"] = int(val)
                except ValueError:
                    pass
    return pins


def _norm_opamp_pin(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    n = name.upper().replace(" ", "")
    if n in ("IN+", "+IN", "INP", "NONINV", "+"):
        return "In+"
    if n in ("IN-", "-IN", "INN", "INV", "-"):
        return "In-"
    if n in ("V+", "VCC", "VP", "+V", "VDD", "VS+"):
        return "V+"
    if n in ("V-", "VEE", "VN", "-V", "VSS", "VS-"):
        return "V-"
    if n in ("OUT", "OUTPUT", "VOUT", "O"):
        return "OUT"
    return None


def _roles_from_asy(kind: str, pins: List[Dict[str, Any]]) -> Optional[List[Tuple[str, int, int]]]:
    roles = _ROLES[kind]
    if len(pins) != len(roles):
        return None
    if kind == "OPAMP":
        by_name = {_norm_opamp_pin(p["name"]): p for p in pins}
        if None not in by_name and set(by_name) == set(roles):
            return [(r, by_name[r]["x"], by_name[r]["y"]) for r in roles]
    orders = [p["order"] for p in pins]
    ordered = sorted(pins, key=lambda p: p["order"]) if all(o is not None for o in orders) and len(set(orders)) == len(pins) else pins
    return [(r, p["x"], p["y"]) for r, p in zip(roles, ordered)]


# ---------------------------------------------------------------------------
# Netlist data model
# ---------------------------------------------------------------------------

@dataclass
class Element:
    name: str
    kind: str                       # 'R' | 'C' | 'L' | 'V' | 'OPAMP'
    symbol: str
    nodes: Dict[str, str]           # pin role -> node label
    value_text: Optional[str] = None
    ac_magnitude: float = 0.0       # voltage sources only
    pin_source: str = "built-in"    # where the pin layout came from

    def __repr__(self) -> str:      # compact, readable in logs
        return f"Element({self.name}:{self.kind} {self.nodes})"


def _eval_expression(expr: str, env: Dict[str, float]) -> Optional[float]:
    """Tiny, guarded evaluator for '{R1*2}'-style parameter expressions."""
    if not re.fullmatch(r"[\w\s.+\-*/()^]*", expr):
        return None
    py = re.sub(r"(?<![\w.])[A-Za-z_]\w*", lambda m: m.group(0).lower(), expr.replace("^", "**"))
    for ident in set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", py)):
        if ident not in env:
            return None
    try:
        return float(eval(py, {"__builtins__": {}}, dict(env)))  # noqa: S307 - guarded above
    except Exception:
        return None


@dataclass
class SchematicNetlist:
    path: Optional[Path]
    elements: List[Element]
    ground: str
    params: Dict[str, float] = field(default_factory=dict)
    ac_directive: Optional[Tuple[str, int, float, float]] = None   # (sweep, points, fstart, fstop)
    warnings: List[str] = field(default_factory=list)
    dangling_pins: int = 0

    # -- convenience views ------------------------------------------------
    @property
    def nodes(self) -> List[str]:
        out = {n for e in self.elements for n in e.nodes.values()}
        out.discard(self.ground)
        return sorted(out)

    @property
    def passives(self) -> List[Element]:
        return [e for e in self.elements if e.kind in ("R", "C", "L")]

    @property
    def sources(self) -> List[Element]:
        return [e for e in self.elements if e.kind == "V"]

    @property
    def opamps(self) -> List[Element]:
        return [e for e in self.elements if e.kind == "OPAMP"]

    def element(self, name: str) -> Element:
        for e in self.elements:
            if e.name.lower() == name.lower():
                return e
        raise KeyError(name)

    def resolve_node(self, name: str) -> str:
        """Case-insensitive node lookup; accepts 'V(vout)' and combined 'a/b' labels."""
        key = re.sub(r"^[Vv]\((.*)\)$", r"\1", name.strip()).lower()
        for n in self.nodes + [self.ground]:
            if key == n.lower() or key in [p.lower() for p in n.split("/")]:
                return n
        raise ValueError(f"Node '{name}' not found. Nodes in this schematic: {self.nodes + [self.ground]}")

    # -- values -----------------------------------------------------------
    def resolve_values(self, values: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """Numeric value of every R/C/L. Priority: explicit `values[InstName]`,
        then the schematic's own Value (a literal, or a {param}/{expression}
        resolved from `values`, then from .param directives).
        Raises MissingValuesError naming every component that stays unresolved."""
        user = {k.lower(): float(v) for k, v in (values or {}).items()}
        env = {**{k.lower(): v for k, v in self.params.items()}, **user}
        out: Dict[str, float] = {}
        missing: List[str] = []
        for e in self.passives:
            v: Optional[float] = user.get(e.name.lower())
            if v is None and e.value_text:
                tok = e.value_text.strip().strip('"').strip()
                if tok.startswith("{") and tok.endswith("}"):
                    v = _eval_expression(tok[1:-1], env)
                elif tok:
                    v = parse_spice_value(tok.split()[0])
            if v is None:
                missing.append(e.name)
            elif not (v > 0 and math.isfinite(v)):
                raise ValueError(f"{e.name} must be positive and finite, got {v}")
            else:
                out[e.name] = v
        if missing:
            raise MissingValuesError(
                f"No numeric value for: {', '.join(missing)}. Pass values={{'{missing[0]}': ...}} "
                "(keys are InstNames or .param names), or set a Value/.param in the schematic."
            )
        return out

    # -- reporting --------------------------------------------------------
    def to_spice(self) -> str:
        lines = [f"* netlist recovered from {self.path if self.path else 'schematic'} (nodes named by this module, not LTspice)"]
        for e in self.elements:
            if e.kind in ("R", "C", "L"):
                lines.append(f"{e.name} {e.nodes['1']} {e.nodes['2']} {e.value_text or '?'}")
            elif e.kind == "V":
                lines.append(f"{e.name} {e.nodes['+']} {e.nodes['-']} AC {e.ac_magnitude:g}")
            else:
                n = e.nodes
                lines.append(f"* {e.name} op-amp ({e.symbol}): In+={n['In+']} In-={n['In-']} V+={n['V+']} V-={n['V-']} OUT={n['OUT']}")
        return "\n".join(lines)

    def summary(self) -> str:
        lines = [f"Schematic netlist ({len(self.elements)} elements, {len(self.nodes) + 1} nets, ground='{self.ground}')"]
        for e in self.elements:
            lines.append(f"  {e.name:6s} {e.kind:5s} {e.nodes}   [pins: {e.pin_source}]")
        if self.ac_directive:
            lines.append(f"  .ac {self.ac_directive[0]} {self.ac_directive[1]} {self.ac_directive[2]:g} {self.ac_directive[3]:g}")
        if self.dangling_pins:
            lines.append(f"  WARNING: {self.dangling_pins} pin(s) do not touch any wire")
        for w in self.warnings:
            lines.append(f"  note: {w}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# .asc parsing
# ---------------------------------------------------------------------------

def _on_segment(pt: Point, a: Point, b: Point) -> bool:
    (x, y), (x1, y1), (x2, y2) = pt, a, b
    if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) != 0:
        return False
    return min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2)


class _DSU:
    def __init__(self) -> None:
        self.p: Dict[Point, Point] = {}

    def find(self, a: Point) -> Point:
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: Point, b: Point) -> None:
        self.p[self.find(a)] = self.find(b)


def parse_schematic(
    path: Union[str, Path],
    extra_symbol_dirs: Optional[Sequence[Union[str, Path]]] = None,
) -> SchematicNetlist:
    """Recover the netlist from an LTspice .asc file. See the module docstring."""
    path = Path(path)
    if path.suffix.lower() != ".asc":
        raise SchematicParseError(
            f"Only .asc schematics are supported (got '{path.suffix}'). Open the circuit in LTspice and save it as .asc."
        )
    if not path.exists():
        raise FileNotFoundError(path)

    wires: List[Tuple[Point, Point]] = []
    flags: List[Tuple[Point, str]] = []
    symbols: List[Dict[str, Any]] = []
    directives: List[str] = []
    cur: Optional[Dict[str, Any]] = None

    for line in _read_text(path).splitlines():
        m = re.match(r"WIRE\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*$", line)
        if m:
            x1, y1, x2, y2 = map(int, m.groups())
            wires.append(((x1, y1), (x2, y2)))
            continue
        m = re.match(r"FLAG\s+(-?\d+)\s+(-?\d+)\s+(\S+)\s*$", line)
        if m:
            flags.append(((int(m.group(1)), int(m.group(2))), m.group(3)))
            continue
        m = re.match(r"SYMBOL\s+(\S+)\s+(-?\d+)\s+(-?\d+)\s+(\S+)\s*$", line)
        if m:
            cur = {"type": m.group(1), "x": int(m.group(2)), "y": int(m.group(3)), "rot": m.group(4), "attr": {}}
            symbols.append(cur)
            continue
        m = re.match(r"SYMATTR\s+(\S+)\s*(.*)$", line)
        if m and cur is not None:
            cur["attr"][m.group(1)] = m.group(2).strip()
            continue
        m = re.match(r"TEXT\s+-?\d+\s+-?\d+\s+\S+\s+\d+\s*!(.*)$", line)
        if m:
            directives += [d.strip() for d in m.group(1).split("\\n") if d.strip()]

    warnings: List[str] = []
    params: Dict[str, float] = {}
    ac: Optional[Tuple[str, int, float, float]] = None
    for d in directives:
        low = d.lower()
        if low.startswith(".param"):
            for name, val in re.findall(r"(\w+)\s*=\s*([^\s=]+)", d[6:]):
                v = parse_spice_value(val)
                if v is not None:
                    params[name] = v
                else:
                    warnings.append(f".param {name}={val} is an expression/unparsed; supply it via values= if a component uses it")
        elif low.startswith(".ac"):
            parts = d.split()
            if len(parts) >= 5:
                n = parse_spice_value(parts[2]); f0 = parse_spice_value(parts[3]); f1 = parse_spice_value(parts[4])
                if None not in (n, f0, f1):
                    ac = (parts[1].lower(), int(n), float(f0), float(f1))
        elif low.startswith((".step", ".temp")):
            warnings.append(f"'{d}' is ignored by the analytical derivation (it describes a simulation, not the circuit)")

    dsu = _DSU()
    for a, b in wires:
        dsu.union(a, b)
    # A wire end that lands in another wire's interior is a T-junction.
    for a, b in wires:
        for pt in (a, b):
            for c, d in wires:
                if (c, d) != (a, b) and _on_segment(pt, c, d):
                    dsu.union(pt, c)
    for pt, _ in flags:
        dsu.find(pt)
    by_name: Dict[str, List[Point]] = {}
    for pt, nm in flags:
        by_name.setdefault(nm, []).append(pt)
    for pts in by_name.values():
        for p in pts[1:]:
            dsu.union(pts[0], p)

    sym_dirs = default_symbol_dirs(path.parent, extra_symbol_dirs)
    elements: List[Element] = []
    dangling = 0
    pin_points: List[Tuple[Element, str, Point]] = []

    for sy in symbols:
        base = sy["type"].replace("\\", "/").split("/")[-1].lower()
        attr = sy["attr"]
        name = attr.get("InstName")
        if not name:
            raise SchematicParseError(f"Symbol '{sy['type']}' at ({sy['x']},{sy['y']}) has no InstName")
        if base in _IGNORABLE:
            continue

        asy = find_symbol_file(sy["type"], sym_dirs)
        builtin = _BUILTIN_SYMBOLS.get(base)
        kind: Optional[str] = builtin[0] if builtin else None
        pins: Optional[List[Tuple[str, int, int]]] = None
        source = "built-in"

        if asy is not None:
            raw_pins = _parse_asy_pins(asy)
            if kind is None:
                # Unknown symbol: accept it only if its file looks like an op-amp (5 recognisable pins).
                names = {_norm_opamp_pin(p["name"]) for p in raw_pins}
                if len(raw_pins) == 5 and names == set(_ROLES["OPAMP"]):
                    kind = "OPAMP"
            if kind is not None:
                pins = _roles_from_asy(kind, raw_pins)
                if pins is not None:
                    source = f"{asy.name}"
        if kind is None and base == "current" and "AC" not in " ".join(attr.values()).upper():
            warnings.append(f"{name}: DC current source treated as an open circuit for AC")
            continue
        if kind is None and ("opamp" in base or sy["type"].lower().startswith("opamps")):
            kind = "OPAMP"
            warnings.append(
                f"{name}: symbol '{sy['type']}' not found as .asy; assumed the standard op-amp pin layout. "
                "Pass extra_symbol_dirs=[<LTspice lib/sym folder>] so the real pin positions are used."
            )
            pins = _STD_OPAMP
            source = "assumed standard layout"
        if kind is None:
            raise UnsupportedSchematicError(f"{name}: symbol '{sy['type']}' is not supported. {_UNSUPPORTED_HINT}")
        if pins is None:
            pins = builtin[1] if builtin else _STD_OPAMP
            if builtin and not builtin[2] and asy is None:
                warnings.append(
                    f"{name}: '{sy['type']}.asy' not found; using built-in pin offsets that were not verified "
                    "against the real symbol. Pass extra_symbol_dirs=[<LTspice lib/sym folder>] to be sure."
                )
            elif builtin is None and kind == "OPAMP" and source == "built-in":
                source = "assumed standard layout"

        el = Element(name=name, kind=kind, symbol=sy["type"], nodes={}, pin_source=source)
        el.value_text = attr.get("Value")
        if kind == "V":
            mags = [m_ for t in (attr.get("Value", ""), attr.get("Value2", ""), attr.get("SpiceLine", ""))
                    for m_ in re.findall(r"\bAC\s+([^\s]+)", t, flags=re.I)]
            if mags:
                mag = parse_spice_value(mags[0])
                el.ac_magnitude = float(mag) if mag is not None else 0.0
            el.value_text = None
        if kind in ("C", "L") and "Rser" in " ".join([attr.get("SpiceLine", ""), attr.get("SpiceLine2", "")]):
            warnings.append(f"{name}: series resistance (Rser) in SpiceLine is ignored")
        for role, dx, dy in pins:
            ox, oy = _orient(sy["rot"], dx, dy)
            pin_points.append((el, role, (sy["x"] + ox, sy["y"] + oy)))
        elements.append(el)

    # A pin that sits on a wire's interior still connects to that wire.
    for el, role, pt in pin_points:
        if pt in dsu.p:
            continue
        for a, b in wires:
            if _on_segment(pt, a, b):
                dsu.union(pt, a)
                break
    known_pts = set(dsu.p)
    pins_at: Dict[Point, int] = {}
    for _, _, pt in pin_points:
        pins_at[pt] = pins_at.get(pt, 0) + 1
    for el, role, pt in pin_points:
        # Two pins sitting on the same point DO connect (as in LTspice); only a lone pin touching nothing dangles.
        if pt not in known_pts and pins_at[pt] == 1:
            dangling += 1
        dsu.find(pt)

    # Name nets: flag names first, then N001, N002, ...
    names_at: Dict[Point, set] = {}
    for pt, nm in flags:
        names_at.setdefault(dsu.find(pt), set()).add(nm)
    label: Dict[Point, str] = {}
    counter = 0
    for root in sorted({dsu.find(pt) for _, _, pt in pin_points} | set(names_at), key=str):
        if root in names_at:
            label[root] = "/".join(sorted(names_at[root]))
        else:
            counter += 1
            label[root] = f"N{counter:03d}"
    if "0" not in by_name:
        raise SchematicParseError("No ground flag named '0' found in the schematic.")
    ground = label[dsu.find(by_name["0"][0])]
    for el, role, pt in pin_points:
        el.nodes[role] = label[dsu.find(pt)]

    return SchematicNetlist(
        path=path, elements=elements, ground=ground, params=params,
        ac_directive=ac, warnings=warnings, dangling_pins=dangling,
    )


# ---------------------------------------------------------------------------
# Op-amp model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OpAmpModel:
    """Single-pole op-amp: A(s) = a0 / (1 + s/wp), wp = 2*pi*gbw_hz / a0.
    The defaults are typical 741-class numbers, NOT read from your model."""
    a0: float = 2.0e5
    gbw_hz: float = 1.0e6

    @property
    def wp(self) -> float:
        return 2.0 * math.pi * self.gbw_hz / self.a0

    def describe(self) -> str:
        return f"single-pole op-amp (A0={self.a0:g}, GBW={self.gbw_hz:g} Hz)"


OpAmpSpec = Union[str, None, OpAmpModel]


def _opamp_model(opamp: OpAmpSpec) -> Optional[OpAmpModel]:
    if opamp is None or (isinstance(opamp, str) and opamp.lower() == "ideal"):
        return None
    if isinstance(opamp, OpAmpModel):
        return opamp
    raise ValueError("opamp must be 'ideal' or an OpAmpModel(a0=..., gbw_hz=...)")


def _opamp_label(model: Optional[OpAmpModel]) -> str:
    return "ideal op-amp (A -> infinity)" if model is None else model.describe()


# ---------------------------------------------------------------------------
# Symbolic transfer function
# ---------------------------------------------------------------------------

def _roots(coeffs: Sequence[float]) -> np.ndarray:
    c = np.trim_zeros(np.asarray(coeffs, dtype=float), "f")
    return np.roots(c) if len(c) > 1 else np.array([], dtype=complex)


class SymbolicTransferFunction:
    """Exact H(s) = V(output) / V(source) of a netlist, kept symbolic in the
    component values. Build with derive_transfer_function()."""

    def __init__(self, netlist: SchematicNetlist, output: str, source: Optional[str] = None,
                 input_node: Optional[str] = None):
        sp = _sympy()
        self.sp = sp
        self.netlist = netlist
        self.output = netlist.resolve_node(output)
        if self.output == netlist.ground:
            raise ValueError("The output node is ground")
        self.input_node = netlist.resolve_node(input_node) if input_node else None
        self.source = self._pick_source(source)
        self.s = sp.Symbol("s")
        self.symbols = {e.name: sp.Symbol(e.name, positive=True) for e in netlist.passives}
        if any(name == "s" for name in self.symbols):
            raise SchematicParseError("A component is named 's', which clashes with the Laplace variable")
        self._A = sp.Symbol("A_gain")
        self._a0 = sp.Symbol("A_0", positive=True)
        self._wp = sp.Symbol("omega_p", positive=True)
        self._H_gain = self._solve(gain=self._A) if netlist.opamps else None
        self._H_ideal = self._solve(gain=None)
        self._finite: Optional[Any] = None
        self._cache: Dict[Any, Any] = {}

    # -- construction -----------------------------------------------------
    def _pick_source(self, source: Optional[str]) -> Element:
        srcs = self.netlist.sources
        if source is not None:
            try:
                return self.netlist.element(source)
            except KeyError:
                raise ValueError(f"No source named '{source}'. Sources: {[e.name for e in srcs]}")
        active = [e for e in srcs if e.ac_magnitude != 0]
        if len(active) == 1:
            return active[0]
        if not active:
            raise ValueError("No voltage source has an AC magnitude ('AC 1' in Value/Value2) -- cannot define H(s).")
        raise ValueError(f"Several AC sources ({[e.name for e in active]}); choose one with source='NAME'.")

    def _solve(self, gain: Optional[Any]) -> Any:
        """gain=None -> ideal op-amps (V+ = V-); otherwise the VCVS gain expression."""
        sp, net, s = self.sp, self.netlist, self.s
        gnd = net.ground
        nodes = net.nodes
        V = {n: sp.Symbol("V_" + re.sub(r"\W", "_", n)) for n in nodes}
        v = lambda n: 0 if n == gnd else V[n]
        I_v = {e.name: sp.Symbol("Iv_" + e.name) for e in net.sources}
        I_o = {e.name: sp.Symbol("Io_" + e.name) for e in net.opamps}
        kcl: Dict[str, Any] = {n: 0 for n in nodes}

        def add(n: str, x: Any) -> None:
            if n != gnd:
                kcl[n] = kcl[n] + x

        extra: List[Any] = []
        for e in net.passives:
            a, b = e.nodes["1"], e.nodes["2"]
            X = self.symbols[e.name]
            y = 1 / X if e.kind == "R" else (s * X if e.kind == "C" else 1 / (s * X))
            i = y * (v(a) - v(b))
            add(a, i)
            add(b, -i)
        for e in net.sources:
            p, m = e.nodes["+"], e.nodes["-"]
            add(p, I_v[e.name])
            add(m, -I_v[e.name])
            extra.append(v(p) - v(m) - (1 if e is self.source else 0))
        for e in net.opamps:
            add(e.nodes["OUT"], I_o[e.name])
            diff = v(e.nodes["In+"]) - v(e.nodes["In-"])
            extra.append(diff if gain is None else v(e.nodes["OUT"]) - gain * diff)

        unknowns = list(V.values()) + list(I_v.values()) + list(I_o.values())
        sol = sp.solve(list(kcl.values()) + extra, unknowns, dict=True)
        out_sym = V[self.output]
        if not sol or out_sym not in sol[0] or (sol[0][out_sym].free_symbols & set(unknowns)):
            raise ValueError(
                "The MNA system is singular or the output is undetermined"
                + (" for ideal op-amps -- an op-amp without negative feedback has no ideal-limit H(s); "
                   "use opamp=OpAmpModel(...)." if gain is None and net.opamps else ".")
            )
        H = sol[0][out_sym]
        if self.input_node is not None and self.input_node != gnd:
            H = H / sol[0][V[self.input_node]]
        return sp.cancel(sp.together(H))

    # -- expressions ------------------------------------------------------
    def expression(self, opamp: OpAmpSpec = "ideal") -> Any:
        """The exact H(s) as a SymPy expression (symbols are the InstNames)."""
        model = _opamp_model(opamp)
        if model is None or not self.netlist.opamps:
            return self._H_ideal
        if self._finite is None:
            sp = self.sp
            gain = self._a0 * self._omega_p_expr()
            self._finite = sp.cancel(sp.together(self._H_gain.subs(self._A, gain)))
        return self._finite

    def _omega_p_expr(self) -> Any:
        return self._wp / (self.s + self._wp)

    def latex(self, opamp: OpAmpSpec = "ideal") -> str:
        """H(s) typeset from the actual derived expression (never hand-written)."""
        sp = self.sp
        expr = self.expression(opamp)
        try:
            expr = sp.factor(expr)
        except Exception:
            pass
        text = "H(s) = " + sp.latex(expr)
        if _opamp_model(opamp) is not None and self.netlist.opamps:
            text += r",\ \ \omega_p = 2\pi f_{GBW}/A_0"
        return text

    # -- numeric evaluation ----------------------------------------------
    def _subs(self, values: Optional[Dict[str, float]], opamp: OpAmpSpec) -> Dict[Any, Any]:
        sp = self.sp
        resolved = self.netlist.resolve_values(values)
        subs = {self.symbols[n]: sp.Rational(repr(float(v))) for n, v in resolved.items()}
        model = _opamp_model(opamp)
        if model is not None and self.netlist.opamps:
            subs[self._a0] = sp.Rational(repr(float(model.a0)))
            subs[self._wp] = sp.Rational(repr(float(model.wp)))
        return subs

    def _polys(self, values: Optional[Dict[str, float]], opamp: OpAmpSpec):
        sp = self.sp
        subs = self._subs(values, opamp)
        key = (tuple(sorted((str(k), str(v)) for k, v in subs.items())), repr(_opamp_model(opamp)))
        if key in self._cache:
            return self._cache[key]
        expr = self.expression(opamp).subs(subs)
        num, den = sp.fraction(sp.cancel(sp.together(expr)))
        pn, pd = sp.Poly(num, self.s), sp.Poly(den, self.s)
        lc = pd.LC()
        self._cache[key] = (pn, pd, lc)
        return self._cache[key]

    def num_den(self, values: Optional[Dict[str, float]] = None, opamp: OpAmpSpec = "ideal") -> Tuple[np.ndarray, np.ndarray]:
        """Numerator/denominator coefficients (highest power first), denominator made monic,
        after EXACT rational cancellation of common factors."""
        pn, pd, lc = self._polys(values, opamp)
        return (np.array([float(c / lc) for c in pn.all_coeffs()]),
                np.array([float(c / lc) for c in pd.all_coeffs()]))

    def _nroots(self, poly) -> np.ndarray:
        if poly.degree() < 1:
            return np.array([], dtype=complex)
        try:
            return np.array([complex(r) for r in poly.nroots(n=30, maxsteps=1000)])
        except Exception:
            return _roots([float(c) for c in poly.all_coeffs()])

    def zeros(self, values: Optional[Dict[str, float]] = None, opamp: OpAmpSpec = "ideal") -> np.ndarray:
        return self._nroots(self._polys(values, opamp)[0])

    def poles(self, values: Optional[Dict[str, float]] = None, opamp: OpAmpSpec = "ideal") -> np.ndarray:
        return self._nroots(self._polys(values, opamp)[1])

    def stability_margin(self, values: Optional[Dict[str, float]] = None, opamp: OpAmpSpec = "ideal") -> float:
        """max Re(pole); negative means stable (Hurwitz)."""
        p = self.poles(values, opamp)
        return float(np.max(p.real)) if len(p) else float("-inf")

    def frequency_response(self, freq_hz: Sequence[float], values: Optional[Dict[str, float]] = None,
                           opamp: OpAmpSpec = "ideal") -> np.ndarray:
        """H(j 2 pi f) evaluated directly from the exact expression (no coefficient round-off)."""
        sp = self.sp
        subs = self._subs(values, opamp)
        syms = list(subs.keys())
        fn = sp.lambdify([self.s] + syms, self.expression(opamp), "numpy")
        sv = 1j * 2.0 * np.pi * np.asarray(freq_hz, dtype=float)
        out = fn(sv, *[float(v) for v in subs.values()])
        return np.asarray(out, dtype=complex) * np.ones_like(sv)

    def latex_numeric(self, values: Optional[Dict[str, float]] = None, opamp: OpAmpSpec = "ideal") -> str:
        num, den = self.num_den(values, opamp)
        return transfer_function_to_latex(num, den)


def derive_transfer_function(
    schematic: Union[str, Path, SchematicNetlist],
    output: str = "vout",
    source: Optional[str] = None,
    input_node: Optional[str] = None,
    extra_symbol_dirs: Optional[Sequence[Union[str, Path]]] = None,
) -> SymbolicTransferFunction:
    """Schematic (.asc path or parsed netlist) -> exact symbolic H(s) = V(output)/V(source).

    `input_node`: set it (e.g. 'vin') to define H = V(output)/V(input_node) like
    the IN_SIGNAL of run_my_circuit.py; by default H is relative to the AC source value."""
    net = schematic if isinstance(schematic, SchematicNetlist) else parse_schematic(schematic, extra_symbol_dirs)
    return SymbolicTransferFunction(net, output, source, input_node)


# ---------------------------------------------------------------------------
# Independent numerical reference solver (NOT LTspice)
# ---------------------------------------------------------------------------

def reference_ac_response(
    schematic: Union[str, Path, SchematicNetlist],
    freq_hz: Sequence[float],
    values: Optional[Dict[str, float]] = None,
    opamp: OpAmpSpec = "ideal",
    output: str = "vout",
    source: Optional[str] = None,
    input_node: Optional[str] = None,
) -> np.ndarray:
    """Numerical AC solve of the recovered netlist (batched complex MNA, no SymPy).
    Use it to exercise the whole analytical-vs-empirical pipeline without LTspice;
    it shares the netlist recovery with derive_transfer_function(), so it checks the
    algebra and the fitter, not the schematic parsing."""
    net = schematic if isinstance(schematic, SchematicNetlist) else parse_schematic(schematic)
    resolved = net.resolve_values(values)
    model = _opamp_model(opamp)
    out_node = net.resolve_node(output)
    gnd = net.ground
    nodes = net.nodes
    idx = {n: i for i, n in enumerate(nodes)}
    srcs, amps = net.sources, net.opamps
    if source is not None:
        active = net.element(source)
    else:
        act = [e for e in srcs if e.ac_magnitude != 0]
        if len(act) != 1:
            raise ValueError("Need exactly one AC source (or pass source='NAME')")
        active = act[0]
    n = len(nodes) + len(srcs) + len(amps)
    f = np.asarray(freq_hz, dtype=float)
    sv_all = 1j * 2.0 * np.pi * f
    out = np.empty(len(f), dtype=complex)
    chunk = max(1, 4_000_000 // (n * n))

    for c0 in range(0, len(f), chunk):
        sv = sv_all[c0:c0 + chunk]
        M = np.zeros((len(sv), n, n), dtype=complex)
        rhs = np.zeros(n, dtype=complex)

        def stamp(a: str, b: str, y: np.ndarray) -> None:
            if a != gnd:
                M[:, idx[a], idx[a]] += y
            if b != gnd:
                M[:, idx[b], idx[b]] += y
            if a != gnd and b != gnd:
                M[:, idx[a], idx[b]] -= y
                M[:, idx[b], idx[a]] -= y

        for e in net.passives:
            val = resolved[e.name]
            y = 1.0 / val + 0 * sv if e.kind == "R" else (sv * val if e.kind == "C" else 1.0 / (sv * val))
            stamp(e.nodes["1"], e.nodes["2"], y)
        for j, e in enumerate(srcs):
            col = len(nodes) + j
            p, m = e.nodes["+"], e.nodes["-"]
            if p != gnd:
                M[:, idx[p], col] += 1; M[:, col, idx[p]] += 1
            if m != gnd:
                M[:, idx[m], col] -= 1; M[:, col, idx[m]] -= 1
            rhs[col] = 1.0 if e is active else 0.0
        for j, e in enumerate(amps):
            col = len(nodes) + len(srcs) + j
            o, ip, im = e.nodes["OUT"], e.nodes["In+"], e.nodes["In-"]
            if o != gnd:
                M[:, idx[o], col] += 1
            if model is None:
                if ip != gnd: M[:, col, idx[ip]] += 1
                if im != gnd: M[:, col, idx[im]] -= 1
            else:
                A = model.a0 / (1 + sv / model.wp)
                if o != gnd: M[:, col, idx[o]] += 1
                if ip != gnd: M[:, col, idx[ip]] -= A
                if im != gnd: M[:, col, idx[im]] += A
        try:
            x = np.linalg.solve(M, np.broadcast_to(rhs, (len(sv), n))[..., None])[..., 0]
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular MNA matrix (op-amp without feedback? use a finite OpAmpModel)") from exc
        h = x[:, idx[out_node]]
        if input_node is not None:
            node = net.resolve_node(input_node)
            h = h / (x[:, idx[node]] if node != gnd else 1.0)
        out[c0:c0 + chunk] = h
    return out


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

@dataclass
class RootMatch:
    kind: str                       # 'pole' | 'zero'
    analytical: Optional[complex]
    empirical: Optional[complex]
    rel_error: Optional[float]
    in_band: bool                   # analytical root within 10x the swept band's top edge; an extra fitted
                                    # root with no analytical partner counts only up to 1x the edge

    def row(self) -> str:
        fmt = lambda z: "      --      " if z is None else f"{z.real:+.6g}{z.imag:+.6g}j"
        err = "n/a" if self.rel_error is None else f"{self.rel_error:.2e}"
        band = "" if self.in_band else "  (beyond sweep band)"
        return f"    {fmt(self.analytical):>26s}   {fmt(self.empirical):>26s}   {err:>9s}{band}"


@dataclass
class TransferFunctionComparison:
    analytical_num: np.ndarray
    analytical_den: np.ndarray
    empirical_num: np.ndarray
    empirical_den: np.ndarray
    pole_matches: List[RootMatch]
    zero_matches: List[RootMatch]
    analytical_margin: float
    empirical_margin: float
    opamp_label: str
    sweep_hz: Tuple[float, float]
    n_points: int
    fit_vs_analytical_db: float             # max |dB| difference, fitted vs analytical, over the sweep
    fit_vs_analytical_deg: float
    analytical_vs_data_db: Optional[float] = None
    analytical_vs_data_deg: Optional[float] = None
    fit: Optional[AutoFitResult] = None
    freq_hz: Optional[np.ndarray] = None
    h_data: Optional[np.ndarray] = None
    h_analytical: Optional[np.ndarray] = None
    h_empirical: Optional[np.ndarray] = None
    notes: List[str] = field(default_factory=list)

    @property
    def worst_in_band_error(self) -> float:
        errs = [m.rel_error for m in self.pole_matches + self.zero_matches if m.in_band and m.rel_error is not None]
        return max(errs) if errs else float("nan")

    @property
    def worst_error(self) -> float:
        errs = [m.rel_error for m in self.pole_matches + self.zero_matches if m.rel_error is not None]
        return max(errs) if errs else float("nan")

    @property
    def verdict(self) -> str:
        e = self.worst_in_band_error
        unresolved = any(m.in_band and m.rel_error is None for m in self.pole_matches + self.zero_matches)
        if unresolved or not np.isfinite(e):
            return "DISAGREE (an in-band pole/zero has no counterpart)"
        if e < 1e-3:
            return "AGREE"
        if e < 5e-2:
            return "CLOSE (a few percent apart)"
        return "DISAGREE"

    def summary(self) -> str:
        fa = self.analytical_den, self.analytical_num
        lines = [
            "Analytical (symbolic MNA from the schematic) vs empirical (fitted from AC data)",
            f"  analytical model : {self.opamp_label}",
            f"  analytical order : num={len(self.analytical_num) - 1}, den={len(self.analytical_den) - 1}",
            f"  empirical order  : num={len(self.empirical_num) - 1}, den={len(self.empirical_den) - 1}"
            + (f"  (cond={self.fit.best.condition_number:.3g})" if self.fit is not None else ""),
            f"  sweep            : {self.sweep_hz[0]:g} .. {self.sweep_hz[1]:g} Hz, {self.n_points} points",
            "  Poles                  analytical                    empirical      rel.err",
        ]
        lines += [m.row() for m in self.pole_matches]
        lines.append("  Zeros                  analytical                    empirical      rel.err")
        lines += [m.row() for m in self.zero_matches]
        stable = lambda m: "stable" if m < 0 else "UNSTABLE"
        lines += [
            f"  Stability margin max Re(pole): analytical {self.analytical_margin:.6g} ({stable(self.analytical_margin)})"
            f"  |  empirical {self.empirical_margin:.6g} ({stable(self.empirical_margin)})",
            f"  Fitted vs analytical response over the sweep: max {self.fit_vs_analytical_db:.3g} dB, {self.fit_vs_analytical_deg:.3g} deg",
        ]
        if self.analytical_vs_data_db is not None:
            lines.append(
                f"  Analytical vs measured data over the sweep : max {self.analytical_vs_data_db:.3g} dB, {self.analytical_vs_data_deg:.3g} deg"
            )
        lines.append(f"  Worst relative error: in-band roots {self.worst_in_band_error:.2e}, all roots {self.worst_error:.2e}")
        lines.append(f"  VERDICT: {self.verdict}")
        for n in self.notes:
            lines.append(f"  note: {n}")
        return "\n".join(lines)


def _match_roots(kind: str, analytic: np.ndarray, empirical: np.ndarray, w_lo: float, w_hi: float) -> List[RootMatch]:
    """Optimal one-to-one pairing of analytical and empirical roots (Hungarian when scipy
    is installed, greedy otherwise), then a relative error per pair."""
    scale = lambda a: max(abs(a), w_lo)           # a root at/near the origin has no meaningful relative scale
    out: List[RootMatch] = []
    pairs: List[Tuple[int, int]] = []
    if len(analytic) and len(empirical):
        cost = np.array([[abs(a - e) / scale(a) for e in empirical] for a in analytic])
        try:
            from scipy.optimize import linear_sum_assignment
            r, c = linear_sum_assignment(cost)
            pairs = list(zip(r.tolist(), c.tolist()))
        except Exception:
            used: set = set()
            for i in np.argsort([abs(a) for a in analytic]):
                order = [j for j in np.argsort(cost[i]) if j not in used]
                if order:
                    used.add(int(order[0]))
                    pairs.append((int(i), int(order[0])))
    matched_a = {i for i, _ in pairs}
    matched_e = {j for _, j in pairs}
    for i, j in sorted(pairs, key=lambda p: (analytic[p[0]].real, analytic[p[0]].imag)):
        a, e = complex(analytic[i]), complex(empirical[j])
        out.append(RootMatch(kind, a, e, abs(a - e) / scale(a), abs(a) <= 10 * w_hi))
    for i in range(len(analytic)):
        if i not in matched_a:
            a = complex(analytic[i])
            out.append(RootMatch(kind, a, None, None, abs(a) <= 10 * w_hi))
    for j in range(len(empirical)):
        if j not in matched_e:
            e = complex(empirical[j])           # an extra fitted root above the sweep is not resolved by the data, so not an in-band discrepancy
            out.append(RootMatch(kind, None, e, None, abs(e) <= w_hi))
    return out


def _all_unmatched_empirical(a_poles, e_poles, w_lo, w_hi):
    """Empirical poles with no analytical partner that lie above the swept band."""
    return [m for m in _match_roots("pole", a_poles, e_poles, w_lo, w_hi)
            if m.analytical is None and m.empirical is not None and not m.in_band]


def compare_analytical_vs_empirical(
    schematic: Union[str, Path, SchematicNetlist, SymbolicTransferFunction],
    freq_hz: Sequence[float],
    h_data: Sequence[complex],
    values: Optional[Dict[str, float]] = None,
    opamp: OpAmpSpec = "ideal",
    output: str = "vout",
    source: Optional[str] = None,
    input_node: Optional[str] = None,
    fit: Optional[AutoFitResult] = None,
    max_order: int = 6,
    criterion: str = "bic",
) -> TransferFunctionComparison:
    """Derive H(s) from the schematic, fit H(s) from (freq_hz, h_data), and compare.

    `h_data` is the complex AC response V(out)/V(in) from LTspice (or from
    reference_ac_response() when LTspice is unavailable). Pass `fit` to reuse an
    AutoFitResult you already computed (e.g. the one used for the Monte Carlo run)."""
    tf = schematic if isinstance(schematic, SymbolicTransferFunction) else derive_transfer_function(
        schematic, output=output, source=source, input_node=input_node)
    freq = np.asarray(freq_hz, dtype=float)
    h = np.asarray(h_data, dtype=complex)
    if fit is None:
        fit = auto_fit_transfer_function(freq, h, max_order=max_order, criterion=criterion)
    best = fit.best

    a_num, a_den = tf.num_den(values, opamp)
    a_zeros, a_poles = tf.zeros(values, opamp), tf.poles(values, opamp)
    e_zeros, e_poles = _roots(best.num_coeffs), _roots(best.den_coeffs)
    w_lo, w_hi = 2 * np.pi * float(freq.min()), 2 * np.pi * float(freq.max())
    from .stability import get_resolved_band
    band_on = get_resolved_band() is not None
    e_margin_poles = e_poles[np.abs(e_poles) <= w_hi] if band_on else e_poles
    if band_on and not len(e_margin_poles):
        e_margin_poles = e_poles

    ha = tf.frequency_response(freq, values, opamp)
    he = np.polyval(best.num_coeffs, 1j * 2 * np.pi * freq) / np.polyval(best.den_coeffs, 1j * 2 * np.pi * freq)
    db = lambda x, y: float(np.max(np.abs(20 * np.log10(np.maximum(np.abs(x), 1e-300) / np.maximum(np.abs(y), 1e-300)))))
    deg = lambda x, y: float(np.max(np.abs(np.angle(x / y, deg=True))))

    notes: List[str] = []
    if len(a_poles) != len(e_poles) or len(a_zeros) != len(e_zeros):
        notes.append(
            "analytical and empirical orders differ: roots far outside the swept band cannot be resolved by a fit, "
            "and a vendor op-amp model has internal dynamics the chosen analytical op-amp model does not."
        )
    extra_out_of_band = [m.empirical for m in _all_unmatched_empirical(a_poles, e_poles, w_lo, w_hi)]
    if extra_out_of_band:
        notes.append(
            "the fit has extra root(s) beyond the swept band that the analytical model lacks "
            f"({', '.join(f'{z.real:.4g}{z.imag:+.4g}j' for z in extra_out_of_band)} rad/s): typically the op-amp's own "
            "dynamics. They are only weakly determined by data that stops well below them, so treat their exact "
            "values with caution; they do not count against the in-band agreement."
        )
    if band_on and len(e_margin_poles) < len(e_poles):
        notes.append(f"the empirical stability margin counts only the {len(e_margin_poles)} fitted pole(s) inside the sweep; "
                     f"{len(e_poles) - len(e_margin_poles)} above it are not resolved by the data.")
    if tf.netlist.opamps and _opamp_model(opamp) is None:
        notes.append("ideal op-amp assumed analytically; pass opamp=OpAmpModel(a0, gbw_hz) to include its finite bandwidth.")
    for w in tf.netlist.warnings:
        notes.append(w)
    if fit.sweep_quality is not None and not fit.sweep_quality.is_adequate:
        notes.append("the AC sweep was flagged as inadequate for fitting (see AutoFitResult.summary()).")

    return TransferFunctionComparison(
        analytical_num=a_num, analytical_den=a_den,
        empirical_num=np.asarray(best.num_coeffs), empirical_den=np.asarray(best.den_coeffs),
        pole_matches=_match_roots("pole", a_poles, e_poles, w_lo, w_hi),
        zero_matches=_match_roots("zero", a_zeros, e_zeros, w_lo, w_hi),
        analytical_margin=float(np.max(a_poles.real)) if len(a_poles) else float("-inf"),
        empirical_margin=float(np.max(e_margin_poles.real)) if len(e_margin_poles) else float("-inf"),
        opamp_label=_opamp_label(_opamp_model(opamp)) if tf.netlist.opamps else "passive network (no op-amp)",
        sweep_hz=(float(freq.min()), float(freq.max())), n_points=len(freq),
        fit_vs_analytical_db=db(he, ha), fit_vs_analytical_deg=deg(he, ha),
        analytical_vs_data_db=db(h, ha), analytical_vs_data_deg=deg(h, ha),
        fit=fit, freq_hz=freq, h_data=h, h_analytical=ha, h_empirical=he, notes=notes,
    )
