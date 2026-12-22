#!/usr/bin/env python3
"""Reproduces every number and figure of the paper (no LTspice needed).

    python paper/experiments.py            # writes paper/results.json and paper/figures/*.pdf

What is computed here
  E1  exactness of the vectorised solver against the per-sample exact solution (notch filter)
  E2  throughput of the vectorised solver vs. sample count, and vs. a per-sample symbolic baseline
  E3  sampling noise of the percentiles of a 500-sample run (the LTspice-sized run) and the
      comparison with the percentiles measured with LTspice on the authors' machine (hard-coded below)
  E4  rare-event study: a high-Q Sallen-Key low-pass whose damping term changes sign for a small
      fraction of tolerance draws: P(unstable) from 1e7 samples, vs. Kharitonov and vs. what a
      500-sample LTspice run could resolve
  E5  Kharitonov box vs. the Monte Carlo cloud for the notch

LTspice reference values (measured, not computed here)
  Notch filter, R = 10 kOhm, C = 100 nF, Gaussian tolerances (all seven parts 5 %, 3-sigma),
  500 samples, LTspice with the LM741 macromodel, 8 parallel simulations, .ac dec 100 1 10k (401 points):
  wall time 293.8 s, 201.5 s and 197.2 s in three runs (Intel i7-12700H, LTspice x64 26.0.1); percentiles of max Re(pole) of the last run given in LT_PCT below.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from ltspice_mc import Tolerance, analytical_at_samples, analytical_monte_carlo, derive_transfer_function  # noqa: E402
from ltspice_mc.schematic_analysis import Element, SchematicNetlist  # noqa: E402

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
NOTCH = REPO / "tests" / "data" / "notch_opamp.asc"

# ---- measured with LTspice on the authors' machine (see module docstring) -------------------
PCT = [1, 5, 25, 50, 75, 95, 99]
LT_PCT = [-397.73, -394.26, -387.59, -383.37, -378.57, -371.55, -367.21]
LT_TIMES_S = [293.8, 201.5, 197.2]     # 500 samples each, 8 parallel LTspice processes (i7-12700H)
# per-sample comparison printed by the authors' run (LTspice minus analytical on the same 500 component draws)
LT_PER_SAMPLE = {"mean": -0.03299, "std": 0.1396, "max_abs": 1.493, "rel_median_pct": 0.0002,
                 "rel_p95_pct": 0.0467, "rel_max_pct": 0.3802, "corr": 0.999785}
LT_SAMPLES = 500

# ---- Sallen-Key low-pass through LTspice (examples/circuits/sallen_key_highQ.asc), measured by the authors ----
# All six components Gaussian, 5 % (3-sigma), 500 samples, seed 42, no temperature, LM741 macromodel,
# analytical comparison with a single-pole op-amp (A0 = 2e5, GBW = 1 MHz); .ac dec 100 1 10k (401 points).
SK_ASC = REPO / "examples" / "circuits" / "sallen_key_highQ.asc"
SK_ORDER = ["Rf", "Rg", "C2", "C1", "R2", "R1"]           # registration order = order of the .param lines printed by the run
LT_SK = {
    "n": 500, "stable": 380, "seconds": 248.5,
    "pct": [-1000.6, -768.95, -473.85, -223.2, -14.217, 321.72, 473.05],
    "per_sample": {"mean": -0.2372, "std": 0.06429, "max_abs": 0.4545, "rel_median_pct": 0.0890,
                   "rel_p95_pct": 1.0769, "rel_max_pct": 27.4911, "corr": 1.000000},
    "fit": {"num": 3, "den": 3, "cond": 1.96e10, "rss": 6.903e-14, "re": -222.682, "im": 9927.97,
            "db": 0.0194, "deg": 0.475, "rel_err_inband": 7.99e-5, "n_poles_out_of_band": 1,
            "pole3": -2.38192e6, "gate_default": 1e10, "gate_used": 1e11},
}

# ---- house style (IEEE single column = 3.5 in, double = 7.16 in) ----------------------------
BLUE, ORANGE, GREY, RED = "#0072B2", "#D55E00", "#6B6B6B", "#CC3311"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 400,
    "pdf.fonttype": 42, "axes.titlelocation": "left", "axes.titleweight": "normal",
})


def notch_dists(c2_pct=5.0):
    d = {f"R{i}": Tolerance(10e3, 5.0, kind="gaussian") for i in range(1, 6)}
    d["C1"] = Tolerance(100e-9, 5.0, kind="gaussian")
    d["C2"] = Tolerance(100e-9, c2_pct, kind="gaussian")
    return d


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(c - h, 0.0), c + h


def sallen_key_netlist(rf=19.55e3):
    """Unity-input Sallen-Key low-pass, non-inverting gain K = 1 + Rf/Rg (ideal op-amp)."""
    els = [
        Element("Vin", "V", "voltage", {"+": "vin", "-": "0"}, ac_magnitude=1.0),
        Element("R1", "R", "res", {"1": "vin", "2": "a"}),
        Element("R2", "R", "res", {"1": "a", "2": "b"}),
        Element("C1", "C", "cap", {"1": "a", "2": "out"}),     # feedback capacitor
        Element("C2", "C", "cap", {"1": "b", "2": "0"}),
        Element("Rg", "R", "res", {"1": "inv", "2": "0"}),
        Element("Rf", "R", "res", {"1": "inv", "2": "out"}),
        Element("U1", "OPAMP", "opamp", {"In+": "b", "In-": "inv", "OUT": "out"}),
    ]
    return SchematicNetlist(path=None, elements=els, ground="0")


def sk_dists(tol=1.0):
    d = {n: Tolerance(10e3, tol, kind="gaussian") for n in ("R1", "R2", "Rg")}
    d["Rf"] = Tolerance(19.55e3, tol, kind="gaussian")
    d["C1"] = Tolerance(10e-9, tol, kind="gaussian")
    d["C2"] = Tolerance(10e-9, tol, kind="gaussian")
    return d


def main():
    out = {}
    tf = derive_transfer_function(NOTCH, "vout")
    dists = notch_dists()

    # ---------------------------------------------------------------- E1 exactness
    t0 = time.perf_counter()
    r = analytical_monte_carlo(tf, dists, n_samples=300, seed=7)       # first call: includes the lambdify compile
    out["E2_first_call_s"] = time.perf_counter() - t0
    dev_p, dev_z = 0.0, 0.0
    for i in range(300):
        vals = {n: float(r.parameters[n][i]) for n in r.parameters}
        ep, ez = np.sort_complex(tf.poles(vals)), np.sort_complex(tf.zeros(vals))
        dev_p = max(dev_p, float(np.max(np.abs(np.sort_complex(r.poles[i]) - ep) / np.abs(ep))))
        dev_z = max(dev_z, float(np.max(np.abs(np.sort_complex(r.zeros[i]) - ez) / np.abs(ez))))
    out["E1"] = {"n": 300, "max_rel_dev_poles": dev_p, "max_rel_dev_zeros": dev_z}

    # ---------------------------------------------------------------- E2 throughput
    Ns, Ts = [], []
    for N in (10**3, 10**4, 10**5, 10**6):
        best = min(_time_mc(tf, dists, N, seed=s) for s in (1, 2, 3))
        Ns.append(N)
        Ts.append(best)
    out["E2_throughput"] = {"N": Ns, "seconds": Ts, "samples_per_s": [n / t for n, t in zip(Ns, Ts)]}
    # per-sample symbolic baseline: substitute numbers into the symbolic H(s) and solve, one sample at a time
    vals0 = {n: float(r.parameters[n][0]) for n in r.parameters}
    t0 = time.perf_counter()
    nb = 60
    for i in range(nb):
        vals = {n: float(r.parameters[n][i]) for n in r.parameters}
        tf.poles(vals)
    out["E2_baseline_s_per_sample"] = (time.perf_counter() - t0) / nb
    out["E2_ltspice_s_per_sample"] = [t / LT_SAMPLES for t in LT_TIMES_S]

    # ---------------------------------------------------------------- E3 percentiles & sampling noise
    ref = analytical_monte_carlo(tf, dists, n_samples=200_000, seed=42)
    ref_pct = np.percentile(ref.margin, PCT)
    big = analytical_monte_carlo(tf, dists, n_samples=1_000_000, seed=11)
    m = big.margin.reshape(2000, 500)
    reps = np.percentile(m, PCT, axis=1)                          # (7, 2000)
    sd = reps.std(axis=1)
    lt = np.array(LT_PCT)
    z = (lt - ref_pct) / sd
    p_med = float(np.mean(np.abs(reps[3] - ref_pct[3]) >= abs(lt[3] - ref_pct[3])))
    out["E3"] = {
        "percentiles": PCT, "analytical_200k": ref_pct.tolist(), "ltspice_500": LT_PCT, "ltspice_per_sample": LT_PER_SAMPLE,
        "se_of_500_sample_percentile": sd.tolist(), "z": z.tolist(), "p_two_sided_median": p_med,
        "stable_fraction": ref.stable_fraction, "margin_min": float(ref.margin.min()),
        "margin_max": float(ref.margin.max()),
        "nominal_poles": sorted(ref.nominal_poles.real.tolist()),
        "zero_imag_5_50_95": np.percentile(np.abs(ref.zeros[:, 0].imag), [5, 50, 95]).tolist(),
    }
    # like-for-like: the analytical model on the exact 500 component draws of the LTspice run.
    # MonteCarloEngine.run draws each parameter in the order they were added (seed 42, 500 values each);
    # run_my_circuit.py adds them in the order of result.distributions, which for an .asc schematic is the
    # order of the components in the file: C2, C1, R5, R4, R3, R2, R1 (the order of the ".param" lines it prints).
    ORDER = ["C2", "C1", "R5", "R4", "R3", "R2", "R1"]
    rng42 = np.random.default_rng(42)
    draws = {n: dists[n].sample(500, rng42) for n in ORDER}
    ex = analytical_at_samples(tf, draws)
    ex_pct = np.percentile(ex.margin, PCT)
    sig = {n: dists[n].nominal * dists[n].tolerance_pct / 100.0 / 3.0 for n in ORDER}
    zmean = {n: float((draws[n].mean() - dists[n].nominal) / (sig[n] / np.sqrt(500))) for n in ORDER}
    out["E3_exact_draws"] = {"analytical": ex_pct.tolist(), "diff_ltspice_minus_analytical": (lt - ex_pct).tolist(),
                             "relative_diff_pct": (100 * (lt - ex_pct) / np.abs(ex_pct)).tolist(),
                             "order": ORDER, "median_margin_same_draws": float(np.median(ex.margin)),
                             "draw_mean_z": zmean}
    # convergence of the sample median with N (slope should be -1/2)
    conv = {}
    for N in (500, 5_000, 50_000):
        reps_n = 400 if N < 50_000 else 100
        rr = analytical_monte_carlo(tf, dists, n_samples=N * reps_n, seed=100 + N).margin.reshape(reps_n, N)
        conv[N] = float(np.median(rr, axis=1).std())
    out["E3_median_sd_vs_N"] = conv
    slope = np.polyfit(np.log(list(conv)), np.log(list(conv.values())), 1)[0]
    out["E3_median_sd_slope"] = float(slope)

    # ---------------------------------------------------------------- E5 Kharitonov on the notch
    kh = ref.stability_analysis().kharitonov
    out["E5"] = {"kharitonov_max_real": {k: float(np.max(v.real)) for k, v in kh.roots.items()},
                 "mc_margin_min": float(ref.margin.min()), "mc_margin_max": float(ref.margin.max())}

    # ---------------------------------------------------------------- E4 Sallen-Key rare event
    sk = derive_transfer_function(sallen_key_netlist(), "out")
    skd = sk_dists()
    probe = analytical_monte_carlo(sk, skd, n_samples=20_000, seed=3)
    # independent check of the derived D(s) against the textbook Sallen-Key formula
    P = probe.parameters
    K = 1 + P["Rf"] / P["Rg"]
    a = P["R1"] * P["R2"] * P["C1"] * P["C2"]
    b = P["C2"] * (P["R1"] + P["R2"]) + P["R1"] * P["C1"] * (1 - K)
    prog = probe.den_coeffs                                        # monic, highest power first
    dev = max(np.max(np.abs(prog[:, 1] - b / a) / np.abs(b / a)), np.max(np.abs(prog[:, 2] - 1 / a) * a))
    out["E4_formula_check_max_rel_dev"] = float(dev)
    out["E4_nominal_poles"] = [complex(p) for p in probe.nominal_poles]
    out["E4_nominal_poles"] = [[p.real, p.imag] for p in probe.nominal_poles]

    masks, bnorm = [], None
    t0 = time.perf_counter()
    n_rep, n_chunks, chunk = 3, 10, 1_000_000
    rep_counts = []
    for rep in range(n_rep):
        cnt_rep = 0
        for c in range(n_chunks):
            rc = analytical_monte_carlo(sk, skd, n_samples=chunk, seed=1000 * (rep + 1) + c)
            masks.append(rc.stable_mask)
            cnt_rep += int((~rc.stable_mask).sum())
            if rep == 0 and c == 0:
                bnorm = rc.den_coeffs[:, 1] * np.sqrt(1 / rc.den_coeffs[:, 2])   # = 1/Q at each sample
                kh_sk = rc.stability_analysis().kharitonov
        rep_counts.append(cnt_rep)
    t_sk = time.perf_counter() - t0
    stable = np.concatenate(masks)
    n_tot = len(stable)
    n_unst = int((~stable).sum())
    lo, hi = wilson(n_unst, n_tot)
    out["E4"] = {
        "n_samples": n_tot, "seconds": t_sk, "n_unstable": n_unst, "p_unstable": n_unst / n_tot,
        "ci95": [lo, hi], "replicate_counts_each_1e7": rep_counts,
        "replicate_p": [c / (n_chunks * chunk) for c in rep_counts],
        "kharitonov_stable": bool(kh_sk.all_stable),
        "kharitonov_max_real": {k: float(np.max(v.real)) for k, v in kh_sk.roots.items()},
        "expected_unstable_in_500": 500 * n_unst / n_tot,
        "p_zero_events_in_500": float((1 - n_unst / n_tot) ** 500),
        "ltspice_days_extrapolated_1e7": n_chunks * chunk * float(np.mean(out["E2_ltspice_s_per_sample"])) / 86400,
    }
    # independent closed-form Monte Carlo (different generator, no symbolic code path), same total N
    rng = np.random.default_rng(2024)
    cnt = 0
    for _ in range(n_rep * n_chunks):
        g = lambda nom, n=chunk: nom * (1 + rng.normal(0, 0.01 / 3, n))
        R1, R2, Rg, Rf, C1, C2 = g(10e3), g(10e3), g(10e3), g(19.55e3), g(10e-9), g(10e-9)
        b_ = C2 * (R1 + R2) + R1 * C1 * (1 - (1 + Rf / Rg))
        cnt += int((b_ <= 0).sum())
    lo2, hi2 = wilson(cnt, n_tot)
    out["E4_independent"] = {"n_samples": n_tot, "n_unstable": cnt, "p": cnt / n_tot, "ci95": [lo2, hi2]}

    # running estimate vs N
    Ngrid = np.unique(np.logspace(2, 7.4, 70).astype(int))
    cum = np.cumsum(~stable)
    phat = cum[Ngrid - 1] / Ngrid
    cil = np.array([wilson(int(c), int(n))[0] for c, n in zip(cum[Ngrid - 1], Ngrid)])
    ciu = np.array([wilson(int(c), int(n))[1] for c, n in zip(cum[Ngrid - 1], Ngrid)])


    # ---------------------------------------------------------------- E6 Sallen-Key through LTspice (5 %)
    from ltspice_mc import OpAmpModel
    op = OpAmpModel(a0=2e5, gbw_hz=1e6)
    sk_asc = derive_transfer_function(SK_ASC, output="vout", source="Vin")
    d5 = {"Rf": Tolerance(19.55e3, 5.0, kind="gaussian")}
    for n in ("Rg", "R1", "R2"):
        d5[n] = Tolerance(10e3, 5.0, kind="gaussian")
    for n in ("C1", "C2"):
        d5[n] = Tolerance(10e-9, 5.0, kind="gaussian")
    big_f = analytical_monte_carlo(sk_asc, d5, n_samples=200_000, opamp=op, seed=42)
    big_i = analytical_monte_carlo(sk_asc, d5, n_samples=200_000, seed=42)
    rng6 = np.random.default_rng(42)
    draws6 = {n: d5[n].sample(500, rng6) for n in SK_ORDER}
    rep_f = analytical_at_samples(sk_asc, draws6, opamp=op)
    rep_i = analytical_at_samples(sk_asc, draws6)
    n_lt, k_lt = LT_SK["n"], LT_SK["n"] - LT_SK["stable"]
    p_big = float((~big_f.stable_mask).mean())
    lo6, hi6 = wilson(k_lt, n_lt)
    poles_f = sk_asc.poles(opamp=op)
    pc = np.array(PCT)
    out["E6"] = {
        "p_unstable_200k_finite": p_big, "p_unstable_200k_ideal": float((~big_i.stable_mask).mean()),
        "n_stable_200k_finite": int(big_f.stable_mask.sum()),
        "percentiles": PCT, "analytical_200k": np.percentile(big_f.margin, pc).tolist(),
        "replay_finite": np.percentile(rep_f.margin, pc).tolist(), "ltspice": LT_SK["pct"],
        "diff_ltspice_minus_replay": (np.array(LT_SK["pct"]) - np.percentile(rep_f.margin, pc)).tolist(),
        "replay_stable_finite": int((rep_f.margin < 0).sum()), "replay_stable_ideal": int((rep_i.margin < 0).sum()),
        "ltspice_stable": LT_SK["stable"], "ltspice_unstable": k_lt, "ltspice_p_unstable": k_lt / n_lt,
        "ltspice_ci95": [lo6, hi6],
        "z_vs_200k": float((k_lt / n_lt - p_big) / np.sqrt(p_big * (1 - p_big) / n_lt)),
        "analytic_poles_finite": [[p.real, p.imag] for p in sorted(poles_f, key=lambda z: (z.real, z.imag))],
        "ltspice_seconds": LT_SK["seconds"], "per_sample": LT_SK["per_sample"], "fit": LT_SK["fit"],
        "max_abs_diff_pct": float(np.max(np.abs(100 * (np.array(LT_SK["pct"]) - np.percentile(rep_f.margin, pc))
                                                / np.abs(np.percentile(rep_f.margin, pc))))),
    }

    # ---------------------------------------------------------------- figures
    figure_ltspice_vs_analytical(ref_pct, lt, sd, ex_pct)
    figure_throughput(Ns, Ts, out)
    figure_rare_event(bnorm, Ngrid, phat, cil, ciu, out["E4"]["p_unstable"])

    (HERE / "results.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


def _time_mc(tf, dists, N, seed):
    t0 = time.perf_counter()
    analytical_monte_carlo(tf, dists, n_samples=N, seed=seed)
    return time.perf_counter() - t0


def figure_ltspice_vs_analytical(ref_pct, lt, sd, ex_pct):
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    x = np.arange(len(PCT))
    ax.fill_between(x, -1.96 * sd, 1.96 * sd, color=BLUE, alpha=0.16, lw=0,
                    label="95 % sampling band, 500 samples")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.plot(x, lt - ref_pct, "s", mfc="none", mec=GREY, ms=4.5, mew=1.0,
            label="LTspice $-$ analytical (200k draws)")
    ax.plot(x, lt - ex_pct, "o", color=ORANGE, ms=4.5,
            label="LTspice $-$ analytical (same 500 draws)")
    ax.set_xticks(x, [f"{p}" for p in PCT])
    ax.set_xlabel("percentile of the stability margin")
    ax.set_ylabel(r"difference (rad s$^{-1}$)")
    ax.margins(x=0.06)
    ax.set_ylim(-8.2, 4.2)
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.legend(loc="lower center", handlelength=1.4)
    fig.savefig(FIG / "fig_ltspice_vs_analytical.pdf")
    plt.close(fig)


def figure_throughput(Ns, Ts, out):
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    n = np.array([1e2, 1e7])
    lt = np.mean(out["E2_ltspice_s_per_sample"])
    ax.loglog(Ns, Ts, "o-", color=BLUE, ms=4, lw=1.4, label="vectorised analytical (this work)")
    ax.loglog(n, n * out["E2_baseline_s_per_sample"], "--", color=GREY, lw=1.2,
              label="per-sample symbolic solve")
    ax.loglog(n, n * lt, "-", color=ORANGE, lw=1.4, label="LTspice, 0.4-0.6 s per sample (measured at N = 500)")
    ax.set_xlabel("Monte Carlo samples N")
    ax.set_ylabel("wall time (s)")
    ax.set_xlim(1e2, 1e7)
    ax.set_ylim(1e-3, 1e8)
    ax.set_yticks([1e-2, 1, 1e2, 1e4, 1e6, 1e8])
    ax.legend(loc="upper left", handlelength=1.8)
    fig.savefig(FIG / "fig_throughput.pdf")
    plt.close(fig)


def figure_rare_event(inv_q, Ngrid, phat, cil, ciu, p_final):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.6), gridspec_kw={"wspace": 0.34})
    bins = np.linspace(inv_q.min(), inv_q.max(), 110)
    a.hist(inv_q[inv_q > 0], bins=bins, color=BLUE, lw=0)
    a.hist(inv_q[inv_q <= 0], bins=bins, color=RED, lw=0)
    a.set_yscale("log")
    a.set_ylim(0.6, 1e5)
    a.axvline(0, color="k", lw=0.8)
    a.set_xlabel(r"damping coefficient $b/\sqrt{a}$ of $s^2+(b/a)s+1/a$")
    a.set_ylabel("samples (of $10^6$)")
    a.text(inv_q.min() + 0.01 * (inv_q.max() - inv_q.min()), 2e3, "unstable:\nRe p > 0", color=RED, fontsize=7)
    a.set_title("A tolerance draw can flip the sign of the damping")
    ph = np.where(phat > 0, phat, np.nan)
    b.fill_between(Ngrid, np.maximum(cil, 1e-6), ciu, color=BLUE, alpha=0.2, lw=0, label="95 % Wilson interval")
    b.loglog(Ngrid, ph, color=BLUE, lw=1.4, label=r"estimate $\hat P$(unstable)")
    b.axvline(500, color=ORANGE, lw=1.2)
    b.text(560, 3e-1, "N = 500\n(LTspice-sized run)", color="#8A3B00", fontsize=7, va="top")
    b.set_xlabel("samples N")
    b.set_ylabel("P(unstable)")
    b.set_ylim(1e-5, 1)
    b.set_xlim(1e2, 3e7)
    b.legend(loc="lower right", handlelength=1.6)
    mant, ex = f"{p_final:.1e}".split("e")
    b.set_title(f"$3\\times10^7$ samples resolve $P\\approx{mant}\\times10^{{{int(ex)}}}$")
    fig.savefig(FIG / "fig_rare_event.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
