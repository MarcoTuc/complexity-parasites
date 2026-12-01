"""Figure 4 of the paper: regimes and oscillations of the linear complexity ladder.

Model: host classes c = 0..C, parasites P, Z = 1 - sum_c H_c,

    dH0/dt = H0 (Z - eps Z - delta - P)
    dHc/dt = Hc (rho_c Z - eps Z - delta - alpha_c P) + eps Z H_{c-1}     c = 1..C-1
    dHC/dt = HC (rho_C Z - delta - alpha_C P) + eps Z H_{C-1}            (no mutation to above)
    dP/dt  = P [beta sum_c alpha_c H_c - gamma]

with rho_c = 1 - c r, alpha_c = 1 - c a, kappa = gamma / beta and R0 = S(0) / kappa.

Exact steady states (no ODE needed):
  * parasite-free: Z0 = dH/(1-eps), Poisson(eps/r) truncated at C, S(0) = Sigma_0 (1 - a eps/r);
  * mixed: H0 pins P = (1-eps) Z - dH; the classes are Poisson(lam) truncated at C, with
    lam = eps Z / (r Z - a P) and top weight H_C / H_{C-1} = lam / (C - lam);
  * piled up (all hosts at C): alpha_C H_C = kappa, from R_full = S(0) / [(1 - Z_C)(1 - a C)] on.
Regimes: I R0 < 1; II 1 < R0 < R_n = S(0)/Sigma_n; III Sigma pinned at Sigma_n; OSC the mixed
state is unstable (Hopf at R_H) and the hosts cycle; IV R0 > R_full, all hosts piled up at C.
Stability from the Jacobian at the exact state; the onset depends on beta only through beta/eps.

Panels:
(a) five runs of the C = 2 ladder, one per regime (R0 in --r0-steps: I, II, III, OSC, IV), each shown over its
    own time window: until it settles (I-III, IV), or the last --osc-periods periods of the limit cycle (OSC).
    Stacked: composition x_c(t) (colours c/C on the colour scale of (e), (f)).
(b)-(d) <c>*, sigma_c^2, Sigma* and P* along R0 at the slice a/r = --ar: exact steady state where stable, time
    average (and time variance of <c>(t)) of long ODE runs where it oscillates.
(e) <c>*/C in the (R0, a/r) plane with the regime boundaries; stippled where the mixed state oscillates.
(f) onset of oscillations in the (R0, beta/eps) plane at the slice.

The computed data are cached in data/ (one .npz per block: slice, map, onset, runs); the script redraws from the
cache when it exists and recomputes otherwise (--recompute forces it; any non-default parameter also recomputes,
into its own cache file). The defaults give the C = 2 ladder of the paper (FIG4_distribution); the layout
includes the hand edits of mutation_capacity_ladder/figs/fig4_ladder_v2_C2.pdf (legend beside (b)-(c), no ODE
circles or time-average axes, slice markers and titles on the maps). The earlier C = 5 version: --C 5 --a 0.19 --eps 1e-4 --ar 1.5 --b 0.1
--r0-max 300 --r0-steps 0.6 2.6 16 43 250.

Moved from mutation_capacity_ladder/fig_ladder_fig4_v2.py, run with the C = 2 options (with ladder.py, fig_ladder_regimes.py,
fig_ladder_regimes_v3.py, fig_ladder_regimes_v6.py and fig_ladder_c2_osc.py inlined, as far as used).
Writes fig4_ladder_v2_C2.pdf and fig4_ladder_v2_C2.png next to this script.

Example, from paper_code/:
    uv run FIG4_distribution/fig4_ladder_v2_C2.py
    uv run FIG4_distribution/fig4_ladder_v2_C2.py --recompute
    uv run FIG4_distribution/fig4_ladder_v2_C2.py --cmap lajolla   # old heatmap colours -> *_lajolla.{pdf,png}
"""

import argparse
import copy
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import cmcrameri.cm as cmc
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))    # pubfig.py

import pubfig as pf                     # noqa: E402

SHADE = ["#ffffff", "#f1ede6", "#e4edf3", "#efe6ef"]   # regimes I-IV, as in ../FIG2_regimes
OSC = "#F2CFB2"                                        # oscillating regime
CYC = "#D55E00"                                        # quantities measured over the oscillation (Okabe-Ito vermilion)
PCOL = "#b2182b"                                       # parasites
NAMES = ["I", "II", "III", "OSC", "IV"]


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--C", type=int, default=2, help="top class")
    ap.add_argument("--a", type=float, default=0.45, help="shielding per class (alpha_C > 0 needs C < 1/a)")
    ap.add_argument("--ar", type=float, default=2.0, help="a/r of the slice")
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--dH", type=float, default=0.3)
    ap.add_argument("--b", type=float, default=1.0, help="beta/eps")
    ap.add_argument("--r0-min", type=float, default=0.5)
    ap.add_argument("--r0-max", type=float, default=40.0)
    ap.add_argument("--n", type=int, default=1200, help="R0 points of the exact curves (b)-(d)")
    ap.add_argument("--n-ode", type=int, default=14, help="ODE check points outside the oscillating range")
    ap.add_argument("--n-band", type=int, default=12, help="ODE points inside the oscillating range (about 2x this)")
    ap.add_argument("--t-max", type=float, default=2e7, help="length of the ODE checks")
    ap.add_argument("--ar-min", type=float, default=1.0)
    ap.add_argument("--ar-max", type=float, default=8.0)
    ap.add_argument("--nx", type=int, default=260, help="R0 points of (e)")
    ap.add_argument("--ny", type=int, default=160, help="a/r points of (e)")
    ap.add_argument("--r0-steps", type=float, nargs=5, default=[0.6, 1.4, 4.0, 10.5, 30.0],
                    help="R0 of the five runs of (a)")
    ap.add_argument("--p-seed", type=float, default=1e-2, help="parasites seeded in the runs of I and II")
    ap.add_argument("--n-onset", type=int, default=320, help="R0 points of (f)")
    ap.add_argument("--nb-onset", type=int, default=150, help="beta/eps points of (f)")
    ap.add_argument("--t-run", type=float, default=3e7, help="length of each regime run")
    ap.add_argument("--osc-periods", type=int, default=3)
    ap.add_argument("--t-cap", type=float, default=1e7, help="longest window shown")
    ap.add_argument("--nudge", type=float, default=0.5, help="start of OSC: own steady state tilted (any start works)")
    ap.add_argument("--h-panel", type=float, default=0.72, help="height of (b)-(d), inches")
    ap.add_argument("--iii-step", type=float, default=1.6, help="III starts from the steady state at R0 / iii_step")
    ap.add_argument("--settle-tol", type=float, default=5e-3, help="settled when x_c and P stay within this")
    ap.add_argument("--out", default="fig4_ladder_v2_C2", help="output stem next to this script")
    ap.add_argument("--recompute", action="store_true", help="recompute the data even if cached in data/")
    ap.add_argument("--cmap", choices=("batlow", "lajolla"), default="batlow",
                    help="colour map; lajolla appends _lajolla to the output stem")
    args = ap.parse_args()
    args.defaults = ap.parse_args([])
    return args


# =========================================================================== model
@dataclass(frozen=True)
class Ladder:
    r: float = 0.05        # complexity cost per step, rho_c = 1 - c r
    a: float = 0.25        # shielding per step, alpha_c = 1 - c a
    eps: float = 1e-2      # complexification rate c -> c+1
    dH: float = 0.1        # host decay delta
    beta: float = 0.13     # parasite burst size
    kappa: float = 0.5     # K = gamma / beta
    C: int = 20            # top class

    def with_(self, **kw) -> "Ladder":
        return replace(self, **kw)

    @property
    def gamma(self) -> float:
        return self.kappa * self.beta

    def rates(self):
        c = np.arange(self.C + 1)
        rho, alpha = 1 - c * self.r, 1 - c * self.a
        out = np.full(self.C + 1, self.eps)
        out[-1] = 0.0                                  # no mutation above C
        return rho, alpha, out


def rhs_log(t, u, p: Ladder, rates):
    """Per-capita rates in log variables u = log(H_0..H_C, P): rare classes keep their relative precision."""
    rho, alpha, out = rates
    H, P = np.exp(np.minimum(u[:-1], 50.0)), np.exp(min(u[-1], 50.0))
    Z = 1.0 - H.sum()
    f = np.empty_like(u)
    f[:-1] = (rho - out) * Z - p.dH - alpha * P
    f[1:-1] += p.eps * Z * np.exp(np.clip(u[:-2] - u[1:-1], -700.0, 700.0))   # inflow from c-1, per capita
    f[-1] = p.beta * alpha @ H - p.gamma
    return f


def jac_log(t, u, p: Ladder, rates):
    rho, alpha, out = rates
    H, P = np.exp(np.minimum(u[:-1], 50.0)), np.exp(min(u[-1], 50.0))
    Z = 1.0 - H.sum()
    R = np.exp(np.clip(u[:-2] - u[1:-1], -700.0, 700.0))                      # H_{c-1}/H_c, c = 1..C
    s = rho - out
    s[1:] = s[1:] + p.eps * R
    n = len(u)
    J = np.zeros((n, n))
    J[:-1, :-1] = -np.outer(s, H)                                             # through Z
    i = np.arange(1, n - 1)
    J[i, i - 1] += p.eps * Z * R
    J[i, i] -= p.eps * Z * R
    J[:-1, -1] = -alpha * P
    J[-1, :-1] = p.beta * alpha * H
    return J


def model(args, C, b=None, kappa=0.5):
    return Ladder(r=args.a / args.ar, a=args.a, eps=args.eps, dH=args.dH, beta=(b or args.b) * args.eps,
                  C=C, kappa=kappa)


def s0(p):
    """S(0) = Sigma_0 (1 - a <c>_0) in the parasite-free state; <c>_0 = eps/r for every C > eps/r."""
    Z0 = p.dH / (1 - p.eps)
    return (1 - Z0) * (1 - p.a * p.eps / p.r)


def sigma_n(p):
    return 1 - p.dH / (1 - p.eps - p.r / p.a)


def z_top(p):
    """Z at which lam = eps Z / (r Z - a P(Z)) reaches C."""
    C = p.C
    return C * p.a * p.dH / (p.eps - C * p.r + C * p.a * (1 - p.eps))


def r_full(p):
    return s0(p) / ((1 - z_top(p)) * (1 - p.a * p.C))


def poisson_c(lam, C):
    """Truncated Poisson of the ladder: x_c ~ lam^c / c! for c < C, x_C ~ lam^C / C! * C / (C - lam)."""
    c = np.arange(C + 1)
    lw = c * np.log(lam) - np.r_[0.0, np.cumsum(np.log(c[1:]))]
    lw[-1] += np.log(C / (C - lam))
    w = np.exp(lw - lw.max())
    return w / w.sum()


def steady(p):
    """(H, P, kind) of the exact steady state at p.kappa; kind is 'free', 'mixed' or 'piled'."""
    S0 = s0(p)
    if p.kappa >= S0:
        Z = p.dH / (1 - p.eps)
        return (1 - Z) * poisson_c(p.eps / p.r, p.C), 0.0, "free"
    lam = lambda Z: p.eps * Z / (p.r * Z - p.a * ((1 - p.eps) * Z - p.dH))
    F = lambda Z: (1 - Z) * (1 - p.a * lam(Z)) - p.kappa
    Z0, Zt = p.dH / (1 - p.eps), z_top(p) * (1 - 1e-13)
    if p.kappa <= S0 / r_full(p) or F(Zt) >= 0:
        aC = 1 - p.a * p.C
        H = np.zeros(p.C + 1)
        H[-1] = p.kappa / aC
        Z = 1 - H[-1]
        return H, ((1 - p.r * p.C) * Z - p.dH) / aC, "piled"
    Z = brentq(F, Z0, Zt, xtol=1e-16, rtol=1e-15)
    return (1 - Z) * poisson_c(lam(Z), p.C), (1 - p.eps) * Z - p.dH, "mixed"


def jacobian(p, H, P):
    """Jacobian of (H_0..H_C, P) in the original variables."""
    rho, alpha, out = p.rates()
    n = p.C + 1
    Z = 1 - H.sum()
    g = (rho - out) * Z - p.dH - alpha * P
    J = np.zeros((n + 1, n + 1))
    J[:n, :n] = -np.outer(H * (rho - out), np.ones(n))           # through Z
    J[1:n, :n] -= p.eps * np.outer(H[:-1], np.ones(n))            # inflow eps Z H_{c-1}, through Z
    J[np.arange(n), np.arange(n)] += g
    J[np.arange(1, n), np.arange(n - 1)] += p.eps * Z
    J[:n, n] = -alpha * H
    J[n, :n] = p.beta * alpha * P
    J[n, n] = p.beta * alpha @ H - p.gamma
    return J


def growth(p):
    """Largest real part of the Jacobian at the exact steady state."""
    H, P, _ = steady(p)
    return np.linalg.eigvals(jacobian(p, H, P)).real.max()


def r_hopf(p, n=300):
    """First R0 in (R_n, R_full) where the mixed state loses stability, or NaN."""
    S0, Rf = s0(p), r_full(p)
    lo = max(1.0, 0.98 * S0 / sigma_n(p))
    grid = np.geomspace(lo, Rf * (1 - 1e-6), n)
    f = lambda R0: growth(p.with_(kappa=S0 / R0))
    vals = np.array([f(R) for R in grid])
    k = np.flatnonzero(vals > 0)
    if len(k) == 0:
        return np.nan
    if k[0] == 0:
        return grid[0]
    return brentq(f, grid[k[0] - 1], grid[k[0]], xtol=1e-10)


# =========================================================================== data
# ---- (b)-(d): exact curves along R0 at the slice, and ODE checks
def curves(args, C, R0):
    p = model(args, C)
    S0 = s0(p)
    out = np.full((len(R0), 5), np.nan)                  # Sigma, P, <c>, var, stable
    c = np.arange(C + 1)
    for i, R in enumerate(R0):
        q = p.with_(kappa=S0 / R)
        H, P, _ = steady(q)
        x = H / H.sum()
        m = x @ c
        stable = np.linalg.eigvals(jacobian(q, H, P)).real.max() < 0
        out[i] = H.sum(), P, m, x @ c ** 2 - m ** 2, stable
    return out


def ode(job):
    """Time averages of Sigma, P, <c>, var, min/max of <c> and var, mean class of all hosts over the cycle, and
    the time variance of <c>(t), over the second half of a run from the exact state, perturbed. LSODA first;
    Radau where LSODA fails (it blows up on some strongly relaxational cycles at eps = 1e-4)."""
    args, C, R0 = job
    p = model(args, C)
    p = p.with_(kappa=s0(p) / R0)
    H, P, _ = steady(p)
    u0 = np.log(np.maximum(np.r_[H, max(P, 1e-8)], 1e-12))
    u0 = u0 + 0.05 * np.cos(np.arange(len(u0)))
    T = args.t_max
    for method in ("LSODA", "Radau"):
        sol = solve_ivp(rhs_log, (0.0, T), u0, args=(p, p.rates()), jac=jac_log, method=method,
                        rtol=1e-8, atol=1e-10, t_eval=np.linspace(0.5 * T, T, 20001))
        if sol.status != 0 or (method == "Radau" and not np.isfinite(sol.y).all()):
            continue
        Hs, Ps = np.exp(sol.y[:-1]), np.exp(sol.y[-1])
        c = np.arange(C + 1)[:, None]
        S = Hs.sum(0)
        m = (c * Hs).sum(0) / S
        v = (c ** 2 * Hs).sum(0) / S - m ** 2
        cbar = (c * Hs).sum(0).mean() / S.mean()   # mean class of all hosts over the cycle
        res = np.array([S.mean(), Ps.mean(), m.mean(), v.mean(), m.min(), m.max(), v.min(), v.max(), cbar,
                        m.var()])
        if method == "Radau" or np.isfinite(res[0]):
            return res
    return np.full(10, np.nan)


def compute_slice(args):
    C = args.C
    R0 = np.geomspace(args.r0_min, args.r0_max, args.n)
    D = {"R0": R0, f"curve_{C}": curves(args, C, R0)}
    p = model(args, C)
    Rf, Rh = r_full(p), r_hopf(p)
    pts = list(np.geomspace(0.7, min(1.25 * Rf, args.r0_max), args.n_ode))
    if np.isfinite(Rh):                       # dense near onset, where the amplitude grows steeply
        pts = [R for R in pts if not Rh <= R < Rf]
        pts += list(Rh * (Rf / Rh) ** np.geomspace(1e-3, 0.3, args.n_band // 3))   # onset
        pts += list(np.geomspace(Rh, Rf, args.n_band + 2)[1:-1])                  # bulk
        pts += list(Rf * (1 - np.geomspace(1e-3, 3e-2, args.n_band // 4)))        # pile-up
    jobs = [(args, C, R) for R in sorted(pts)]
    with ProcessPoolExecutor() as pool:
        D["ode"] = np.array(list(pool.map(ode, jobs)))
    D["ode_C"] = np.array([j[1] for j in jobs])
    D["ode_R0"] = np.array([j[2] for j in jobs])
    D["ode_Rh"], D["ode_Rf"] = np.array([Rh]), np.array([Rf])
    D["S0"], D["Sn"] = s0(p), sigma_n(p)
    print(f"  ODE checks: {int(np.isnan(D['ode'][:, 0]).sum())} of {len(jobs)} failed")
    return D


# ---- (e): (R0, a/r) map
def map_row(job):
    """<c>*/C, oscillating flag and kind of steady state along R0, and R_n, R_full, at one a/r."""
    args, ar, R0 = job
    q = copy.copy(args)
    q.ar = ar
    C = args.C
    p = model(q, C)
    S0 = s0(p)
    m, osc, kind = np.full(len(R0), np.nan), np.zeros(len(R0), bool), np.zeros(len(R0))
    for j, R in enumerate(R0):
        pj = p.with_(kappa=S0 / R)
        H, P, k = steady(pj)
        m[j] = (np.arange(C + 1) @ H) / H.sum() / C
        kind[j] = {"free": 0, "mixed": 1, "piled": 2}[k]
        if k == "mixed":
            ev = np.linalg.eigvals(jacobian(pj, H, P))
            osc[j] = (ev.real > 0).any() and (np.abs(ev[ev.real > 0].imag) > 0).any()
    Sn = sigma_n(p)
    return m, osc, kind, (S0 / Sn if Sn > 0 else np.nan), r_full(p)


def compute_map(args):
    R0 = np.geomspace(args.r0_min, args.r0_max, args.nx)
    AR = np.linspace(args.ar_min, args.ar_max, args.ny)
    with ProcessPoolExecutor() as pool:
        out = list(pool.map(map_row, [(args, ar, R0) for ar in AR]))
    return {"R0": R0, "AR": AR, "m": np.array([o[0] for o in out]), "osc": np.array([o[1] for o in out]),
            "kind": np.array([o[2] for o in out]), "Rn": np.array([o[3] for o in out]),
            "Rf": np.array([o[4] for o in out])}


# ---- (f): onset of oscillations in (R0, beta/eps)
def onset_row(job):
    """Largest real part on the (beta/eps, R0) grid, -1 where the state is not mixed; and <c>*/C along R0."""
    args, C, R0, bs = job
    p = model(args, C)
    S0 = s0(p)
    G = np.full((len(bs), len(R0)), -1.0)
    m = np.empty(len(R0))
    for j, R in enumerate(R0):
        H, P, k = steady(p.with_(kappa=S0 / R))
        m[j] = (np.arange(C + 1) @ H) / H.sum() / C
        if k != "mixed":
            continue
        for i, b in enumerate(bs):
            G[i, j] = np.linalg.eigvals(jacobian(model(args, C, b=b).with_(kappa=S0 / R), H, P)).real.max()
    return G, m


def compute_onset(args):
    R0 = np.geomspace(args.r0_min, args.r0_max, args.n_onset)
    bs = np.geomspace(1e-3, 1e2, args.nb_onset)
    chunks = np.array_split(R0, 16)
    with ProcessPoolExecutor() as pool:
        out = list(pool.map(onset_row, [(args, args.C, ch, bs) for ch in chunks]))
    return {"oR0": R0, "obs": bs, "oG": np.concatenate([o[0] for o in out], axis=1),
            "om": np.concatenate([o[1] for o in out])}


# ---- (a): one run per regime
def regime_run(job):
    """One run at R0; returns the shown window (t from 0, x_c(t), P(t))."""
    args, R0, osc, init, R_prev = job
    from scipy.signal import find_peaks
    C = args.C
    p0 = model(args, C)
    S0 = s0(p0)
    p = p0.with_(kappa=S0 / R0)
    if init == "free":                                         # parasite-free hosts, parasites seeded
        H, _, _ = steady(p0.with_(kappa=S0 / 0.5))
        u0 = np.log(np.r_[H, args.p_seed])
    elif init == "self":                                       # own steady state, tilted towards complex hosts
        H, P, _ = steady(p)
        u0 = np.log(np.r_[H * np.exp(args.nudge * (np.arange(C + 1) - C / 2) / C), (1 + 0.2 * args.nudge) * P])
    else:                                                      # steady state of the regime below: R0 raised
        H, P, _ = steady(p0.with_(kappa=S0 / R_prev))
        u0 = np.log(np.r_[H, P])
    T = args.t_run
    sol = solve_ivp(rhs_log, (0, T), u0, args=(p, p.rates()), jac=jac_log, method="Radau", rtol=1e-8,
                    atol=1e-10, dense_output=True)
    tt = np.r_[0.0, np.geomspace(1.0, T, 40000)]
    Y = sol.sol(tt)
    Hs = np.exp(Y[:-1])
    x = Hs / Hs.sum(0)
    if osc:                                                    # last osc_periods periods of the cycle
        tl = np.linspace(0.7 * T, T, 60001)
        ml = np.arange(C + 1) @ (lambda h: h / h.sum(0))(np.exp(sol.sol(tl)[:-1]))
        k, _ = find_peaks(-ml, prominence=0.3 * np.ptp(ml))
        per = np.diff(tl[k]).mean()
        t1 = tl[k[-1]] + 0.5 * per
        t0 = t1 - args.osc_periods * per
    else:                                                      # until the composition has settled
        dev = np.abs(x - x[:, -1:]).max(0)
        bad = np.flatnonzero(dev > args.settle_tol)
        t1 = min(1.25 * tt[bad[-1]] if len(bad) else 1e5, args.t_cap)
        t0 = 0.0
    tw = np.linspace(t0, t1, 3001)
    Yw = sol.sol(tw)
    Hw = np.exp(Yw[:-1])
    return tw - t0, Hw / Hw.sum(0), np.exp(Yw[-1])


def compute_runs(args):
    inits = {"I": "free", "II": "free", "III": "prev", "OSC": "self", "IV": "prev"}
    prev = {"III": args.r0_steps[2] / args.iii_step, "IV": args.r0_steps[2]}
    jobs = [(args, R0, name == "OSC", inits[name], prev.get(name)) for R0, name in zip(args.r0_steps, NAMES)]
    with ProcessPoolExecutor() as pool:
        out = list(pool.map(regime_run, jobs))
    D = {}
    for name, (t, x, P) in zip(NAMES, out):
        D[f"t_{name}"], D[f"x_{name}"], D[f"P_{name}"] = t, x, P
    return D


# =========================================================================== figure
def r0_axis(a_, lo, hi, label=r"$R_0$", ticks=(0.5, 1, 2, 5, 10, 20, 50, 100, 200)):
    a_.set_xscale("log")
    a_.set_xlim(lo, hi)
    a_.set_xticks([t for t in ticks if lo <= t <= hi])
    a_.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    a_.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a_.set_xlabel(label)


def style(a_):
    a_.tick_params(which="both", direction="out", top=False, right=False)
    a_.spines["top"].set_visible(False)
    a_.spines["right"].set_visible(False)


def twin(a_, label, color):
    t = a_.twinx()
    t.set_ylabel(label, color=color)
    t.tick_params(axis="y", colors=color, direction="out")
    t.spines["top"].set_visible(False)
    t.spines["left"].set_visible(False)
    t.spines["right"].set_color(color)
    return t


def figure(args, D, M, Q):
    V = pf.use("aps", **{"xtick.direction": "out", "ytick.direction": "out"})
    # Fixed geometry in inches, so that edges and labels line up across the columns:
    #   tops of (a) and (e) at yT, bottoms of (d) and (f) at y0; one x for the y-labels of each column, one for the
    #   right-axis labels of (b)-(d), one y for the x-labels of (d) and (f), one row for the two colour keys.
    #   The height h of (b)-(d) is set; the width wL of the left column then follows from the alignment
    #   2 s_m + g_ef = a_s + g_a + 3 h + 2 g_bc, with s_m = Wd - xM - 0.08 and xM = xL + wL + mid.
    Wd = pf.figsize("double", 1.0, venue=V)[0]
    xL, gap_a, mid = 0.50, 0.13, 1.52                         # mid: right labels of (b)-(d), class key, map labels
    y0, g_ef, g_bc, g_a, h = 0.52, 0.24, 0.12, 0.42, args.h_panel
    rmar = 0.62                                               # right margin: vertical colour bar of the maps
    K = Wd - xL - mid - rmar
    wL = (2 * K + g_ef + 4 * gap_a / 5 - g_a - 3 * h - 2 * g_bc) / 2.2
    a_s = (wL - 4 * gap_a) / 5                                # side of the small squares
    xM = xL + wL + mid                                        # the maps
    s_m = Wd - xM - rmar
    yT = y0 + 2 * s_m + g_ef
    Hf = yT + 0.34
    fig = plt.figure(figsize=(Wd, Hf))
    box = lambda x, y, w, hh: [x / Wd, y / Hf, w / Wd, hh / Hf]
    tas = [fig.add_axes(box(xL + k * (a_s + gap_a), yT - a_s, a_s, a_s)) for k in range(5)]
    tx = tas[0]
    ax = fig.add_axes(box(xL, y0, wL, h))
    cx = fig.add_axes(box(xL, y0 + h + g_bc, wL, h), sharex=ax)
    bx = fig.add_axes(box(xL, y0 + 2 * (h + g_bc), wL, h), sharex=ax)
    ox = fig.add_axes(box(xM, y0, s_m, s_m))
    mx = fig.add_axes(box(xM, y0 + s_m + g_ef, s_m, s_m), sharex=ox)
    x_yl, x_yr, x_ym, y_xl = 0.20, xL + wL + 0.36, xM - 0.48, y0 - 0.30   # label lines, figure inches

    def ylab(a_, x_in):
        w_in = a_.get_position().width * Wd
        a_.yaxis.set_label_coords((x_in - a_.get_position().x0 * Wd) / w_in, 0.5)

    def xlab(a_):
        a_.xaxis.set_label_coords(0.5, (y_xl - y0) / (a_.get_position().height * Hf))
    ink, fs = pf.INK, V.base - 1.5
    lo, hi = args.r0_min, args.r0_max
    for a_ in tas + [bx, cx, ax, mx, ox]:
        style(a_)
    C = args.C

    # ---------------- (a) one small panel per regime, each with its own time window
    if args.cmap == "lajolla":                                 # old heatmap map: lajolla reversed, first 70%
        seq = mpl.colors.ListedColormap(cmc.lajolla_r(np.linspace(0, 0.7, 256)))
    else:                                                      # as the minimal-model heatmap (../FIG3_minimal_heatmap)
        seq = pf.cmap("sequential")
    W, Wh = ("white", ink) if args.cmap == "batlow" else (ink, "white")   # overlays on low / high values
    ccol = [seq(c / C) for c in range(C + 1)]
    for k, (ta, name) in enumerate(zip(tas, NAMES)):
        t, x = Q[f"t_{name}"], Q[f"x_{name}"]
        e = int(np.floor(np.log10(t[-1])))
        ta.stackplot(t / 10 ** e, x, colors=ccol, lw=0)
        ta.set_xlim(0, t[-1] / 10 ** e)
        ta.set_ylim(0, 1)
        ta.set_box_aspect(1)                                   # square and boxed
        for sp in ta.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.8)
        ta.xaxis.set_major_locator(mpl.ticker.MaxNLocator(2, prune="upper"))
        ta.set_xlabel(rf"$t$ ($10^{{{e}}}$)", fontsize=fs, labelpad=1)
        ta.tick_params(labelsize=fs)
        ta.set_title(name, fontsize=V.base - 1, pad=3)
        if k > 0:
            ta.set_yticklabels([])
    tx.set_ylabel(r"$x_c$")
    tx.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.5))
    tx.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    for ta in tas[1:]:
        ta.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.5))
    kx = fig.add_axes(box(xL + wL + 0.36, yT - a_s, 0.09, a_s))     # class key, vertical, between (a) and (e)
    kmap = mpl.colors.ListedColormap(ccol)
    kb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.BoundaryNorm(np.arange(C + 2) - 0.5, C + 1), cmap=kmap),
                      cax=kx, orientation="vertical", ticks=np.arange(C + 1))
    kb.set_label(r"class $c$", fontsize=fs, labelpad=2)
    kb.ax.tick_params(labelsize=fs, length=2, pad=1)
    kb.outline.set_linewidth(0.5)

    # ---------------- (b)-(d) along R0
    R0, cur = D["R0"], D[f"curve_{C}"]
    Rn = D["S0"] / D["Sn"]
    Rh, Rf = D["ode_Rh"][0], D["ode_Rf"][0]
    st = cur[:, 4].astype(bool)
    at = lambda R, j: cur[np.argmin(np.abs(R0 - R)), j]
    k = D["ode_C"] == C
    o, Ro = D["ode"][k], D["ode_R0"][k]
    osc = (Ro >= Rh) & (Ro < Rf)
    bounds = (1.0, Rn, Rh, Rf)
    spans = list(zip((lo,) + bounds, bounds + (hi,), SHADE[:3] + [OSC, SHADE[3]], NAMES))

    def cycle(a_, j, y0, y1, color=ink):
        a_.plot(np.r_[Rh, Ro[osc], Rf], np.r_[y0, o[osc, j], y1], color=color, lw=1.1, ls=(0, (3, 1.5)), zorder=3)

    for a_ in (bx, cx, ax):
        for x0, x1, col, name in spans:
            a_.axvspan(x0, x1, color=col, lw=0, zorder=0)
            a_.text(np.sqrt(x0 * x1), 0.93, name, ha="center", va="top", fontsize=fs - 0.5, color=ink,
                    transform=a_.get_xaxis_transform(), zorder=5,
                    bbox=dict(boxstyle="square,pad=0.1", fc=col, ec="none"))
        for e in bounds:
            a_.axvline(e, color=ink, lw=0.6, zorder=1.5)
        for R in args.r0_steps:
            a_.axvline(R, color=ink, lw=0.6, ls=(0, (1, 1.5)), zorder=1.6)
    # (b) mean
    bx.plot(R0, np.where(st, cur[:, 2], np.nan), color=ink, lw=1.1)
    cycle(bx, 8, at(Rh, 2), C)
    bx.set_ylim(-0.2, C + 1.6)
    bx.set_ylabel(r"$\langle c\rangle^*$")
    # (c) variance; time variance of <c>(t)
    cx.plot(R0, np.where(st, cur[:, 3], np.nan), color=ink, lw=1.1)
    cycle(cx, 9, 0.0, 0.0, color=CYC)                          # time variance of <c>(t), same axis
    vmax = np.nanmax(np.r_[cur[st, 3], o[osc, 9]])
    cx.set_ylim(-0.03 * vmax, 1.35 * vmax)
    cx.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
    cx.set_ylabel(r"$\sigma_c^2$")
    # (d) hosts and parasites
    ax.plot(R0, np.where(st, cur[:, 0], np.nan), color=ink, lw=1.1)
    cycle(ax, 0, at(Rh, 0), at(Rf, 0))
    ax.set_ylim(0, 1.25)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.5))
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    ax.set_ylabel(r"$\Sigma^*$")
    px = twin(ax, r"$P^*$", PCOL)
    px.plot(R0, np.where(st, cur[:, 1], np.nan), color=PCOL, lw=1.1, zorder=3)
    cycle(px, 1, at(Rh, 1), at(Rf, 1), color=PCOL)
    px.set_ylim(0, 1.25 * np.nanmax(cur[:, 1]))
    px.yaxis.set_major_locator(mpl.ticker.MultipleLocator(1))
    px.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    for a_ in (bx, cx):
        a_.tick_params(labelbottom=False)
    r0_axis(ax, lo, hi, r"$R_0 = S(0)/\kappa$")
    handles = [mpl.lines.Line2D([], [], color=ink, lw=1.1, label="steady state"),
               mpl.lines.Line2D([], [], color=ink, lw=1.1, ls=(0, (3, 1.5)), label="time average"),
               mpl.lines.Line2D([], [], color=CYC, lw=1.1, ls=(0, (3, 1.5)), label="time variance")]
    # legend in the gap right of (b)-(c), one entry per row
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=((xL + wL + 0.10) / Wd, (y0 + 2 * h + 1.5 * g_bc) / Hf),
               ncol=1, frameon=False, fontsize=fs - 1.5, handlelength=1.3, handletextpad=0.4, labelspacing=1.8,
               borderaxespad=0.0)

    # ---------------- (e) regime map (R0, a/r)
    Rm, AR = M["R0"], M["AR"]
    mesh = mx.pcolormesh(Rm, AR, M["m"], cmap=seq, vmin=0, vmax=1, shading="gouraud", rasterized=True)
    with mpl.rc_context({"hatch.color": "white", "hatch.linewidth": 0.4}):
        mx.contourf(Rm, AR, M["osc"].astype(float), levels=[0.5, 1.5], colors="none", hatches=["......"], zorder=2)
    ar_cpx = 1 / (1 - args.dH - args.eps)
    ok = AR > ar_cpx * 1.002
    mx.axvline(1.0, color=W, lw=0.9, zorder=3)
    mx.plot(np.where(ok, M["Rn"], np.nan), AR, color=W, lw=0.9, zorder=3)
    mx.plot(np.where(ok & (M["Rf"] < 10 * hi), M["Rf"], np.nan), AR, color="white", lw=0.9, zorder=3)
    slice_marker = dict(marker=">", mfc="white", mec=ink, mew=0.6, ms=5, clip_on=False, zorder=5)
    mx.axhline(args.ar, color=W, lw=0.8, ls=(0, (1, 1.5)), zorder=4)   # the slice of (a)-(d), (f)
    mx.plot([lo], [args.ar], **slice_marker)
    mx.set_title(rf"$\beta/\epsilon={args.b:g}$", loc="right", fontsize=fs + 0.5, pad=2)
    mx.text(0.75, 5.0, "I", ha="center", va="center", fontsize=V.base, color=W)
    mx.text(2.0, 1.25, "II", ha="center", va="center", fontsize=V.base, color=W)
    mx.text(2.6, 6.4, "III", ha="center", va="center", fontsize=V.base, color=W)
    mx.text(10.0, 6.2, "OSC", ha="center", va="center", fontsize=fs, color=Wh)
    mx.text(25.0, 4.5, "IV", ha="center", va="center", fontsize=V.base, color=Wh)
    mx.set_ylim(AR[0], AR[-1])
    mx.set_ylabel(r"$a/r$")
    mx.tick_params(labelbottom=False)
    cax = fig.add_axes(box(xM + s_m + 0.12, y0 + 0.5 * s_m, 0.09, s_m + g_ef))   # vertical, centred on (e)-(f)
    cb = fig.colorbar(mesh, cax=cax, orientation="vertical", ticks=[0, 0.2, 0.4, 0.6, 0.8, 1])
    cb.set_label(r"mean complexity $\langle c\rangle^*/C$", fontsize=fs, labelpad=3)
    cb.ax.tick_params(labelsize=fs, length=2, pad=1)
    cb.outline.set_linewidth(0.5)

    # ---------------- (f) onset of oscillations in (R0, beta/eps) at the slice, regimes of the same ladder
    oR, obs, oG = Q["oR0"], Q["obs"], Q["oG"]
    ox.pcolormesh(oR, obs, np.repeat(Q["om"][None, :], len(obs), axis=0), cmap=seq, vmin=0, vmax=1,
                  shading="gouraud", rasterized=True)
    on = (oG > 0).astype(float)
    with mpl.rc_context({"hatch.color": "white", "hatch.linewidth": 0.4}):
        ox.contourf(oR, obs, on, levels=[0.5, 1.5], colors="none", hatches=["......"], zorder=2)
    for e, col in ((1.0, W), (Rn, W), (Rf, "white")):
        ox.axvline(e, color=col, lw=0.9, zorder=3)
    ox.axhline(args.b, color=W, lw=0.8, ls=(0, (1, 1.5)), zorder=4)
    ox.plot([lo], [args.b], **slice_marker)
    ox.set_title(rf"$a/r={args.ar:g}$", loc="right", fontsize=fs + 0.5, pad=2)
    yl = 3e1
    for x0, x1, name in ((lo, 1.0, "I"), (1.0, Rn, "II"), (Rn, Rh, "III")):
        ox.text(np.sqrt(x0 * x1), yl, name, ha="center", va="center", fontsize=V.base, color=W)
    ox.text(12.0, 0.15, "OSC", ha="center", va="center", fontsize=fs - 1, color=Wh)
    ox.text(np.sqrt(Rf * hi) * 1.1, 2e-3, "IV", ha="center", va="center", fontsize=V.base, color=Wh)
    ox.set_yscale("log")
    ox.set_ylim(obs[0], obs[-1])
    ox.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10, numticks=10))
    ox.set_ylabel(r"$\beta/\epsilon$")
    r0_axis(ox, lo, hi, r"$R_0 = S(0)/\kappa$", ticks=(1, 10, 100))

    for a_ in (mx, ox):                                      # the maps: square and boxed, as the panels of (a)
        for sp in a_.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.8)
    for a_ in (tx, bx, cx, ax):
        ylab(a_, x_yl)
    ylab(px, x_yr)
    for a_ in (mx, ox):
        ylab(a_, x_ym)
    for a_ in (ax, ox):
        xlab(a_)
    for a_, x_in in ((tx, 0.0), (bx, 0.0), (cx, 0.0), (ax, 0.0), (mx, xM - 0.50), (ox, xM - 0.50)):
        pos = a_.get_position()
        fig.text(x_in / Wd, pos.y1 + 0.05 / Hf, f"({'abcdef'[[tx, bx, cx, ax, mx, ox].index(a_)]})",
                 ha="left", va="bottom", fontsize=V.panel, fontweight="bold",
                 family="cmb10" if pf._cm_serif() else None)
    return fig, V


def main():
    args = parse()
    # cache: data/<block>.npz for the default parameters, data/<block>_<hash>.npz otherwise
    keys = {k: v for k, v in vars(args).items() if k not in ("out", "recompute", "h_panel", "defaults", "cmap")}
    tag = "" if keys == {k: v for k, v in vars(args.defaults).items() if k in keys} else \
        "_" + hashlib.md5(repr(sorted(keys.items())).encode()).hexdigest()[:8]
    data = HERE / "data"
    data.mkdir(exist_ok=True)
    makers = {"slice": compute_slice, "map": compute_map, "onset": compute_onset, "runs": compute_runs}
    out = {}
    for k, make in makers.items():
        fn = data / f"{k}{tag}.npz"
        if fn.exists() and not args.recompute:
            out[k] = dict(np.load(fn))
        else:
            print(f"computing {k} ...")
            out[k] = make(args)
            np.savez(fn, **out[k])
    D, M, Q = out["slice"], out["map"], {**out["onset"], **out["runs"]}
    on = Q["oG"] > 0
    print(f"C = {args.C}, a/r = {args.ar:g}: R_n = {D['S0'] / D['Sn']:.3f}, Hopf (beta/eps = {args.b:g}) = "
          f"{D['ode_Rh'][0]:.3f}, pile-up = {D['ode_Rf'][0]:.3f}; oscillates for beta/eps in "
          f"[{Q['obs'][on.any(1)].min():.3g}, {Q['obs'][on.any(1)].max():.3g}]")
    fig, V = figure(args, D, M, Q)
    if args.cmap != "batlow":
        args.out += f"_{args.cmap}"
    pf.save(fig, HERE / args.out, venue=V, formats=("pdf",), dpi=600)
    pf.save(fig, HERE / args.out, venue=V, formats=("png",), png_dpi=300, check_rules=False)
    print(f"saved {args.out}.pdf, {args.out}.png")


if __name__ == "__main__":
    main()
