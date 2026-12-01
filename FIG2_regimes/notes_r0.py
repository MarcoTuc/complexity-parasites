"""Two-class model: steady state against the parasite reproductive number R_0.

Model (mutation at birth, carrying capacity 1, Z = 1 - H0 - H1):

    dH0/dt = ((1-eps) Z - P - dH) H0
    dH1/dt = ((1-r) Z - (1-a) P - dH) H1 + eps Z H0
    dP/dt  = beta P (H0 + (1-a) H1) - dP P

Panels: (a) total hosts Sigma* (left axis) and parasites P* (right axis), (b) complex
fraction x_1*. Parameters r = 0.1, a = 0.2, eps = 1e-3, delta = dH = 0.1 (beta only sets
time scales).

The sweep is in kappa = K = dP/beta at fixed a/r, plotted against R_0 = K_inv / K with
K_inv = Sigma_0 (1 - a eps / r) = S(0), so parasites invade at R_0 = 1. Four regimes:
    I    R_0 < 1                  parasite-free, x = eps/r
    II   1 < R_0 < R_n            coexistence, hosts track Sigma ~ K (few complex hosts)
    III  R_n < R_0 < R_full       coexistence, hosts pinned near Sigma_n = 1 - delta/(1-eps-r/a),
                                  P_n = (r/a) Z_n and x_1 ~ (1 - K/Sigma_n)/a
    IV   R_0 > R_full             all complex (K < K_cpx)
with R_n = K_inv / Sigma_n and R_full = K_inv / K_cpx. The II/III boundary is a small-eps
crossover, not an exchange of stability. Solid lines: the exact stable steady states (fixed
points from a quadratic in P, stability from the Jacobian); circles: long ODE runs (t = 1e7,
log variables); dashed: the small-eps approximations above.

Moved from mutation_capacity_model/fig_notes_r0.py (with the model code of mutation.py and
fig_notes_bounds.py inlined). Writes notes_r0.pdf and notes_r0.png next to this script.

Example, from paper_code/:
    uv run FIG2_regimes/notes_r0.py
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib as mpl
import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # pubfig.py

import pubfig as pf                           # noqa: E402

INK = "0.12"
HOST, PARA, APPROX = "#1f3b5c", "#d55e00", "#c0392b"   # hosts (ink blue), parasites (Okabe-Ito vermilion), approximations
SHADE = ["#ffffff", "#f1ede6", "#e4edf3", "#efe6ef"]   # regimes I-IV
NAMES = ["I", "II", "III", "IV"]
R0_LABEL = r"parasite reproductive number $R_0 = S(0)/\kappa$"
STEM = "notes_r0"


# ---------------------------------------------------------------------------
# model: exact fixed points and their stability
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Params:
    r: float = 0.05      # complexity cost, rho_0 - rho_1
    a: float = 0.1       # infection shielding, alpha_0 - alpha_1
    eps: float = 1e-4    # complexification rate H0 -> H1
    beta: float = 0.13   # parasite burst size
    dH: float = 0.1      # host decay delta_H
    dP: float = 0.1      # parasite decay delta_P
    K: float = 1.0       # host carrying capacity

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)


@dataclass(frozen=True)
class FixedPoint:
    name: str
    y: np.ndarray            # (H0, H1, P)
    eigvals: np.ndarray

    @property
    def stable(self) -> bool:
        return bool(np.all(self.eigvals.real < 0))

    @property
    def x(self) -> float:
        S = self.y[0] + self.y[1]
        return self.y[1] / S if S > 0 else np.nan


def jacobian(y, p: Params):
    H0, H1, P = y
    k = 1.0 / p.K
    Z = 1.0 - (H0 + H1) * k
    g0 = (1 - p.eps) * Z - P - p.dH
    g1 = (1 - p.r) * Z - (1 - p.a) * P - p.dH
    m = p.eps * Z - k * ((1 - p.r) * H1 + p.eps * H0)   # d(dH1/dt)/dH0 without eps Z
    return np.array([
        [g0 - (1 - p.eps) * k * H0, -(1 - p.eps) * k * H0, -H0],
        [m, g1 + m - p.eps * Z, -(1 - p.a) * H1],
        [p.beta * P, p.beta * (1 - p.a) * P, p.beta * (H0 + (1 - p.a) * H1) - p.dP],
    ])


def _fp(name, y, p):
    y = np.asarray(y, float)
    return FixedPoint(name, y, np.linalg.eigvals(jacobian(y, p)))


def parasite_free(p: Params) -> FixedPoint:
    """P = 0: (1 - eps) Z = dH and x = eps / r. For eps >= r simple hosts cannot
    persist and all hosts are complex, (1 - r) Z = dH. When dH exceeds the birth
    rate of the surviving class hosts die out."""
    if p.eps < p.r:
        S, x = p.K * (1 - p.dH / (1 - p.eps)), p.eps / p.r
    else:
        S, x = p.K * (1 - p.dH / (1 - p.r)), 1.0
    if S <= 0:
        return _fp("extinct", [0.0, 0.0, 0.0], p)
    return _fp("parasite-free", [(1 - x) * S, x * S, 0.0], p)


def coexistence(p: Params) -> list[FixedPoint]:
    """Mixed states with P > 0. With c = 1 - eps, dH0/dt = 0 gives Z = (dH + P)/c,
    and dH1/dt = 0 the class ratio H1/H0 = eps (dH + P) / D with
    D = (r - eps) dH + (r - eps - a c) P. dP/dt = 0, Sigma (H0 + (1-a) H1) = kappa Sigma,
    with Sigma = K (1 - Z) is then a quadratic in P:

        (K/c) (c - dH - P) ((r - a eps) dH + (r - a) P) = kappa (r dH + (r - a c) P)."""
    c = 1 - p.eps
    A = c - p.dH                                   # Sigma > 0  <=>  P < A
    E, F = (p.r - p.a * p.eps) * p.dH, p.r - p.a
    G, H = p.r * p.dH, p.r - p.a * c
    q = p.K / c
    kappa = p.dP / p.beta
    coeffs = [-q * F, q * (A * F - E) - kappa * H, q * A * E - kappa * G]
    roots = np.roots(coeffs) if F != 0 else np.roots(coeffs[1:])
    out = []
    for P in sorted(roots[np.isreal(roots)].real):
        D = (p.r - p.eps) * p.dH + (p.r - p.eps - p.a * c) * P
        if not (0 < P < A and D > 0):              # P > 0, Sigma > 0, 0 < x < 1
            continue
        y = p.eps * (p.dH + P) / D                 # H1 / H0
        S = q * (A - P)
        out.append(_fp("coexistence", [S / (1 + y), S * y / (1 + y), P], p))
    return out


def all_complex(p: Params) -> FixedPoint | None:
    """x = 1 with parasites: beta (1-a) Sigma = dP, P = ((1-r) Z - dH)/(1 - a)."""
    S = p.dP / (p.beta * (1 - p.a))
    Z = 1 - S / p.K
    P = ((1 - p.r) * Z - p.dH) / (1 - p.a)
    if S <= 0 or P <= 0:
        return None
    return _fp("all-complex", [0.0, S, P], p)


def stable_state(p: Params) -> list[FixedPoint]:
    fps = [parasite_free(p), *coexistence(p)]
    ac = all_complex(p)
    if ac is not None:
        fps.append(ac)
    return [fp for fp in fps if fp.stable]


# ---------------------------------------------------------------------------
# analytic thresholds (K = 1)
# ---------------------------------------------------------------------------

def k_inv(ar, eps, dH, r):
    """kappa below which parasites invade: Sigma_0 (1 - a eps / r) = S(0)."""
    return (1 - dH / (1 - eps)) * (1 - eps * ar)


def k_cpx(ar, eps, dH, r):
    """kappa below which all hosts are complex; NaN where the all-complex state cannot be
    stable (a(1-eps) <= r - eps) or K_cpx <= 0."""
    a = np.asarray(ar, float) * r
    den = a * (1 - eps) - (r - eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (1 - a) * (a * (1 - eps - dH) - (r - eps)) / den
    return np.where((den > 0) & (k > 0), k, np.nan)


# ---------------------------------------------------------------------------
# ODE check: long runs in log variables u = log(H0, H1, P), so rare classes keep their
# relative precision (in raw variables LSODA can lose a species below atol)
# ---------------------------------------------------------------------------

Y0 = (0.3, 0.2, 0.05)
T_MAX = 1e7


def rhs_log(t, u, p: Params):
    H0, H1, P = np.exp(np.minimum(u, 50.0))
    Z = 1.0 - (H0 + H1) / p.K
    m = np.exp(np.clip(u[0] - u[1], -700.0, 700.0))      # H0 / H1
    return [(1 - p.eps) * Z - P - p.dH,
            (1 - p.r) * Z - (1 - p.a) * P - p.dH + p.eps * Z * m,
            p.beta * (H0 + (1 - p.a) * H1) - p.dP]


def jac_log(t, u, p: Params):
    H0, H1, P = np.exp(np.minimum(u, 50.0))
    k = 1.0 / p.K
    Z = 1.0 - (H0 + H1) * k
    m = np.exp(np.clip(u[0] - u[1], -700.0, 700.0))
    return np.array([
        [-(1 - p.eps) * k * H0, -(1 - p.eps) * k * H1, -P],
        [-(1 - p.r) * k * H0 + p.eps * m * (Z - k * H0), -(1 - p.r) * k * H1 - p.eps * m * (Z + k * H1), -(1 - p.a) * P],
        [p.beta * H0, p.beta * (1 - p.a) * H1, 0.0],
    ])


def settle(r, beta, eps, dH, ar, kappa):
    """log(H0, H1, P) at T_MAX from Y0."""
    p = Params(r=r, beta=beta, eps=eps, dH=dH, a=ar * r, dP=kappa * beta)
    sol = solve_ivp(rhs_log, (0.0, T_MAX), np.log(Y0), args=(p,), jac=jac_log, method="LSODA",
                    rtol=1e-9, atol=1e-9, t_eval=[T_MAX])
    if sol.status != 0 or not np.isfinite(sol.y).all():
        raise RuntimeError(f"ODE failed at {p}: {sol.message}")
    return sol.y[:, -1]


# ---------------------------------------------------------------------------
# sweep
# ---------------------------------------------------------------------------

def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--dH", type=float, default=0.1)
    ap.add_argument("--r", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=Params.beta)
    ap.add_argument("--ar", type=float, default=2.0, help="shielding-to-cost ratio a/r of the sweep")
    ap.add_argument("--r0-min", type=float, default=0.7)
    ap.add_argument("--r0-max", type=float, default=2.0)
    ap.add_argument("--n", type=int, default=1501, help="points along the sweep")
    ap.add_argument("--ode", type=float, nargs="+", default=[0.8, 0.93, 1.04, 1.09, 1.16, 1.24, 1.32, 1.5, 1.75],
                    help="R_0 of the ODE check points")
    return ap.parse_args()


def k_of(r0, args):
    return k_inv(args.ar, args.eps, args.dH, args.r) / r0


def sigma_n(args):
    return 1 - args.dH / (1 - args.eps - 1 / args.ar)


def exact(args, r0):
    """(Sigma*, P*, x*) of the unique stable state at each R_0; NaN where it is not unique."""
    base = Params(r=args.r, beta=args.beta, eps=args.eps, dH=args.dH, a=args.ar * args.r)
    out = np.full((len(r0), 3), np.nan)
    for i, k in enumerate(k_of(r0, args)):
        st = stable_state(base.with_(dP=k * args.beta))
        if len(st) == 1:
            S = st[0].y[0] + st[0].y[1]
            out[i] = S, st[0].y[2], st[0].x
    return out


def _ode(job):
    args, r0 = job
    H0, H1, P = np.exp(settle(args.r, args.beta, args.eps, args.dH, args.ar, k_of(r0, args)))
    S = H0 + H1
    return S, P, H1 / S


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------

def figure(args, pool):
    r0 = np.logspace(np.log10(args.r0_min), np.log10(args.r0_max), args.n)
    S, P, x = exact(args, r0).T
    ode = np.array(list(pool.map(_ode, [(args, v) for v in args.ode])))

    kin = k_inv(args.ar, args.eps, args.dH, args.r)
    Sn = sigma_n(args)
    Zn = 1 - Sn
    Pn = Zn / args.ar
    r_n, r_full = kin / Sn, kin / k_cpx(args.ar, args.eps, args.dH, args.r)
    edges = [args.r0_min, 1.0, r_n, r_full, args.r0_max]
    print(f"K_inv={kin:.4f}  Sigma_n={Sn:.4f}  P_n={Pn:.4f}  R_n={r_n:.4f}  R_full={r_full:.4f}")

    V = pf.use("aps", **{"xtick.direction": "out", "ytick.direction": "out"})
    fig, (ax, bx) = pf.subplots(2, 1, width="single", height=3.9, venue=V, sharex=True,
                                gridspec_kw={"height_ratios": [1.15, 1]})
    px = ax.twinx()
    for a_ in (ax, bx, px):
        a_.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        a_.tick_params(which="both", direction="out", top=False)
        a_.spines["top"].set_visible(False)
    ax.tick_params(right=False)
    bx.tick_params(right=False)

    # regimes: shading, boundaries, numerals above the top panel
    for a_ in (ax, bx):
        for k in range(4):
            a_.axvspan(edges[k], edges[k + 1], color=SHADE[k], lw=0, zorder=0)
        for e in edges[1:-1]:
            a_.axvline(e, color="0.55", lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    for k in range(4):
        ax.text(np.sqrt(edges[k] * edges[k + 1]), 1.03, NAMES[k], transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=V.base, color=INK)

    dash = dict(color=APPROX, lw=0.8, ls=(0, (4, 2)), zorder=2)
    m2 = (r0 > 1.0) & (r0 < r_n)
    m3 = (r0 >= 0.97 * r_n) & (r0 <= r_full)
    lab = dict(color=APPROX, fontsize=V.base - 1, ha="center", va="bottom", zorder=5)

    # (a) hosts (left) and parasites (right)
    ax.plot(r0[m2], k_of(r0[m2], args), **dash)                  # II: Sigma ~ K
    ax.plot(r0[m3], np.full(m3.sum(), Sn), **dash)               # III: Sigma ~ Sigma_n
    ax.text(np.sqrt(r_n * r_full), Sn + 0.012, r"$\Sigma_n$", **lab)
    ax.plot(r0, S, color=HOST, lw=1.2, zorder=3)
    ax.plot(args.ode, ode[:, 0], "o", mfc="white", mec=HOST, ms=4, mew=0.9, zorder=4)
    px.plot(r0[m3], np.full(m3.sum(), Pn), **dash)               # III: P ~ P_n
    px.text(np.sqrt(r_n * r_full), Pn + 0.008, r"$P_n=\frac{r}{a}Z_n$", **lab)
    px.plot(r0, P, color=PARA, lw=1.2, zorder=3)
    px.plot(args.ode, ode[:, 1], "o", mfc="white", mec=PARA, ms=4, mew=0.9, zorder=4)
    ax.set_ylabel(r"hosts $\Sigma^*$", color=HOST)
    px.set_ylabel(r"parasites $P^*$", color=PARA)
    ax.tick_params(axis="y", colors=HOST)
    px.tick_params(axis="y", colors=PARA)
    ax.spines["left"].set_color(HOST)
    px.spines["right"].set_color(PARA)
    px.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0.5, 0.99)
    px.set_ylim(0, 0.42)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1))
    px.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1))

    # (b) complex fraction
    xlin = (1 - k_of(r0[m3], args) / Sn) / (args.ar * args.r)
    bx.plot(r0[m3], np.where(xlin >= 0, xlin, np.nan), **dash)   # III: x_1 ~ (1 - K/Sigma_n)/a
    bx.plot(r0, x, color=HOST, lw=1.2, zorder=3)
    bx.plot(args.ode, ode[:, 2], "o", mfc="white", mec=HOST, ms=4, mew=0.9, zorder=4)
    bx.set_ylim(-0.04, 1.08)
    bx.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.25))
    bx.set_ylabel(r"complex fraction $x_1^*$")
    bx.set_xlabel(R0_LABEL)
    bx.set_xscale("log")
    bx.set_xlim(args.r0_min, args.r0_max)
    bx.set_xticks([0.7, 1, 1.5, 2])
    bx.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    bx.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    bx.spines["right"].set_visible(False)

    handles = [mpl.lines.Line2D([], [], color=HOST, lw=1.2, label="exact steady state"),
               mpl.lines.Line2D([], [], ls="none", marker="o", mfc="white", mec=HOST, ms=4, mew=0.9,
                                label="ODE integration"),
               mpl.lines.Line2D([], [], color=APPROX, lw=0.8, ls=(0, (4, 2)), label=r"small-$\epsilon$ limits")]
    bx.legend(handles=handles, loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2,
              handletextpad=0.5, labelspacing=0.3)
    pf.panel_labels([ax, bx], venue=V)
    return fig, V


def main():
    args = parse()
    with ProcessPoolExecutor() as pool:
        fig, V = figure(args, pool)
    pf.save(fig, HERE / STEM, venue=V, formats=("pdf",), dpi=600)
    pf.save(fig, HERE / STEM, venue=V, formats=("png",), png_dpi=300, check_rules=False)
    print(f"saved {STEM}.pdf, {STEM}.png")


if __name__ == "__main__":
    main()
