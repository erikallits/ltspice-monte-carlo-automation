"""
runner.py
----------
Thin wrapper around spicelib's SimRunner + AscEditor/SpiceEditor for
launching parameter-varied LTspice runs in parallel and reacting to each
result as soon as it's ready (rather than waiting for the whole batch),
which is what keeps the number of .raw/.log files sitting on disk small
even for large Monte Carlo batches.

spicelib is only imported inside this module's functions/methods (not at
module import time), so the rest of ltspice_mc -- parameter discovery,
distributions, metrics, visualization -- can be imported and unit-tested
even on a machine that doesn't have spicelib or LTspice installed.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

from .param_utils import is_asc_file

_logger = logging.getLogger("ltspice_mc.runner")

RunCallback = Callable[[Optional[str], Optional[str]], None]


class LTspiceRunner:
    """
    Manages one schematic/netlist and a pool of parallel LTspice runs.

    This class deliberately never touches component reference designators:
    every value it sets is a `.param` (via `editor.set_parameters(...)`),
    matching the "circuit-agnostic, .param-only" design constraint -- it has
    no idea whether your circuit has an R1 or an M17, and it doesn't need to.
    """

    def __init__(
        self,
        schematic_path: Union[str, Path],
        output_folder: Union[str, Path] = "./ltspice_mc_temp",
        parallel_sims: int = 4,
        ltspice_exe: Optional[str] = None,
        sim_timeout: float = 600.0,
        extra_instructions: Optional[List[str]] = None,
    ):
        try:
            from spicelib import SimRunner, AscEditor, SpiceEditor
            from spicelib.simulators.ltspice_simulator import LTspice
        except ImportError as exc:
            raise ImportError(
                "spicelib is required to actually run simulations. Install it with:\n"
                "    pip install spicelib\n"
                "(Parameter discovery, distributions, and metric math all work fine "
                "without spicelib -- only launching LTspice itself needs it.)"
            ) from exc

        self.sim_timeout = float(sim_timeout)
        self.output_folder = Path(output_folder)
        self.schematic_path = Path(schematic_path)
        if not self.schematic_path.exists():
            raise FileNotFoundError(f"Schematic/netlist not found: {self.schematic_path}")

        Path(output_folder).mkdir(parents=True, exist_ok=True)

        if ltspice_exe:
            try:
                LTspice.spice_exe = [str(ltspice_exe)]
            except Exception:
                _logger.warning(
                    "Could not override the LTspice executable path via the "
                    "mechanism this version of spicelib exposes; falling back "
                    "to spicelib's auto-detected path. Check spicelib's docs "
                    "for the exact override attribute/method in your installed "
                    "version if auto-detection doesn't find your install.",
                    exc_info=True,
                )

        self.editor = (
            AscEditor(str(self.schematic_path))
            if is_asc_file(self.schematic_path)
            else SpiceEditor(str(self.schematic_path))
        )

        if extra_instructions:
            for instruction in extra_instructions:
                self.editor.add_instruction(instruction)

        self.runner = SimRunner(
            simulator=LTspice,
            parallel_sims=parallel_sims,
            timeout=sim_timeout,
            output_folder=str(output_folder),
        )

    def run_case(self, param_values: Dict[str, float], callback: RunCallback) -> None:
        """
        Set `.param` values for one Monte Carlo sample and queue it for
        (possibly parallel) execution. `callback(raw_path, log_path)` is
        invoked once this specific run finishes; both arguments are None if
        the run aborted before producing files.

        NOTE: this must be called from a single (e.g. the main) thread, in a
        simple loop -- that's the documented spicelib usage pattern for
        parallel batches: mutate the editor, call run(), repeat. SimRunner
        snapshots the netlist into its own run-numbered file on each call,
        so looping here is safe even though multiple LTspice instances end
        up executing concurrently in the background.
        """

        self.editor.set_parameters(**param_values)

        def _wrapped_callback(raw_file, log_file):
            try:
                callback(str(raw_file) if raw_file else None, str(log_file) if log_file else None)
            except Exception:
                _logger.exception("Unhandled exception inside user callback")

        self.runner.run(self.editor, callback=_wrapped_callback, callback_on_error=True)

    def wait_all(self, timeout: Optional[float] = None, abort_on_timeout: bool = False) -> bool:
        """Block until every queued run has finished. Returns True iff every
        run completed successfully (mirrors spicelib's own return value).
        If `timeout` (seconds) passes first, returns False -- and with
        abort_on_timeout=True the stuck LTspice processes are killed.
        Ctrl+C also kills the LTspice processes this run started, so an
        interrupted session does not leave orphaned simulations behind."""
        try:
            return bool(self.runner.wait_completion(timeout=timeout, abort_all_on_timeout=abort_on_timeout))
        except KeyboardInterrupt:
            try:
                self.runner.kill_all_spice()
            except Exception:
                _logger.debug("kill_all_spice() failed after Ctrl+C", exc_info=True)
            raise

    def run_case_blocking(self, param_values: Dict[str, float]) -> "tuple[Optional[str], Optional[str]]":
        """
        Runs exactly one simulation and blocks until it's done, returning
        (raw_path, log_path) (either may be None if the run aborted). Meant
        for sequential callers like an optimizer, which need one result
        before deciding the next point -- don't mix with concurrent
        run_case() calls on the same instance.

        Never waits forever: after `sim_timeout` seconds the simulation is
        stopped and a TimeoutError explains what to check.
        """
        result: Dict[str, Optional[str]] = {"raw": None, "log": None}

        def _callback(raw_path, log_path):
            result["raw"], result["log"] = raw_path, log_path

        started = time.time()
        self.run_case(param_values, callback=_callback)
        finished = self.wait_all(timeout=self.sim_timeout, abort_on_timeout=True)
        if not finished and result["raw"] is None and time.time() - started >= self.sim_timeout - 1:
            raise TimeoutError(
                f"LTspice did not finish within {self.sim_timeout:.0f} s and was stopped.\n"
                "  Check: (1) Task Manager for leftover LTspice.exe processes from earlier attempts "
                "(end them and retry);\n"
                "         (2) the schematic has an analysis directive (e.g. '.ac dec 100 1 1Meg') and a ground;\n"
                "         (3) run  python examples/check_ltspice.py <your schematic>  to see which stage hangs.\n"
                f"  Run files are in: {self.output_folder.resolve()}"
            )
        return result["raw"], result["log"]

    @property
    def n_ok(self) -> int:
        return self.runner.okSim

    @property
    def n_total(self) -> int:
        return self.runner.runno

    def cleanup(self) -> None:
        """Delete any run/log files spicelib is still tracking (best-effort)."""
        try:
            self.runner.cleanup_files()
        except Exception:
            _logger.debug("cleanup_files() failed or is unavailable in this spicelib version", exc_info=True)
