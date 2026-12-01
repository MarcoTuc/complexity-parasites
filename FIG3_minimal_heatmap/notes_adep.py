"""Regime III of the two-class model: how the complex fraction depends on the shielding a.

Model as in ../FIG2_regimes/notes_r0.py (mutation at birth, carrying capacity 1):

    dH0/dt = ((1-eps) Z - P - dH) H0
    dH1/dt = ((1-r) Z - (1-a) P - dH) H1 + eps Z H0
    dP/dt  = beta P (H0 + (1-a) H1) - dP P,          kappa = dP / beta

In regime III the parasite pin Sigma_n (1 - a x_1) = kappa is met by composition alone,

    x_1* = (1 - kappa / Sigma_n(a)) / a,      Sigma_n = K - a dH / (a - r),

so at fixed parasite efficiency a weaker defence (smaller a) needs more complex hosts to
bring the susceptible density down to kappa: x_1* ~ 1/a. The gain is bounded on the weak
side because Sigma_n(a) falls as a -> r: regime III closes where Sigma_n = kappa, and
disappears altogether at a_min = r / (1 - eps - dH), where Sigma_n = 0. The complex
fraction at fixed kappa is therefore zero below the II/III line, peaks just above it,
and decays as 1/a towards strong defences.

    (a) x_1* in the (a, R_0) plane with the eps -> 0 regime boundaries: R_0 = 1 (I/II),
        R_n(a) = S_I / Sigma_n(a) (II/III), R_full(a) = S_I / kappa_cpx(a) (III/IV),
        and the ridge of maximal x_1* at each R_0.
    (b) slices x_1* against a at fixed R_0, coloured by x_1* with the colour map of (a).
Parameters r = 0.1, dH = 0.1, eps = 1e-3, K = 1 (beta only sets time scales).

Moved from mutation_capacity_model/fig_notes_adep.py (with the model code of mutation.py and
fig_notes_bounds.py inlined). Writes notes_adep.pdf and notes_adep.png next to this script.

Example, from paper_code/:
    uv run FIG3_minimal_heatmap/notes_adep.py
    uv run FIG3_minimal_heatmap/notes_adep.py --cmap lajolla     # old heatmap colours -> notes_adep_lajolla.{pdf,png}
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import cmcrameri.cm as cmc
import matplotlib as mpl
import numpy as np
from matplotlib.collections import LineCollection

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # pubfig.py

import pubfig as pf                           # noqa: E402

INK = "0.12"
STEM = "notes_adep"


def seq_cmap(name):
    """'batlow': the paper's sequential map; 'lajolla': the old heatmap map (lajolla reversed, pale yellow to dark
    red, its first 70%)."""
    if name == "lajolla":
        return mpl.colors.ListedColormap(cmc.lajolla_r(np.linspace(0, 0.7, 256)))
    return pf.cmap("sequential")


def overlay(name):
    """Colours of the overlays on the map: on low values (lo) and on high values (hi)."""
    return ("white", INK) if name == "batlow" else (INK, "white")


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
# sweep
# ---------------------------------------------------------------------------

def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r", type=float, default=0.1)
    ap.add_argument("--dH", type=float, default=0.1)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--beta", type=float, default=Params.beta)
    ap.add_argument("--a-min", type=float, default=0.02)
    ap.add_argument("--a-max", type=float, default=1.0)
    ap.add_argument("--r0-min", type=float, default=0.8)
    ap.add_argument("--r0-max", type=float, default=2.2)
    ap.add_argument("--na", type=int, default=321, help="a points of the map and slices")
    ap.add_argument("--nr", type=int, default=261, help="R_0 points of the map")
    ap.add_argument("--slices", type=float, nargs="+", default=[1.15, 1.3, 1.5], help="R_0 of the slices in (b)")
    ap.add_argument("--ns", type=int, default=1601, help="a points of the slices")
    ap.add_argument("--cmap", choices=("batlow", "lajolla"), default="batlow",
                    help="colour map; lajolla writes notes_adep_lajolla.{pdf,png}")
    return ap.parse_args()


def k_inv_a(args, a):
    return k_inv(np.asarray(a) / args.r, args.eps, args.dH, args.r)


def sigma_n(args, a):
    """Sigma_n(a); NaN where regime III cannot exist (Sigma_n <= 0 or a <= r)."""
    a = np.asarray(a, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = 1 - args.dH / (1 - args.eps - args.r / a)
    return np.where((a > args.r) & (s > 0), s, np.nan)


def _row(job):
    """x_1* along a at one R_0 (exact stable state; NaN where not unique)."""
    args, a, r0 = job
    out = np.full(len(a), np.nan)
    base = Params(r=args.r, beta=args.beta, eps=args.eps, dH=args.dH)
    for i, (aa, kk) in enumerate(zip(a, k_inv_a(args, a) / r0)):
        st = stable_state(base.with_(a=float(aa), dP=float(kk) * args.beta))
        if len(st) == 1:
            out[i] = st[0].x
    return out


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------

def figure(args, pool):
    a = np.linspace(args.a_min, min(args.a_max, 0.999), args.na)      # a = 1 is singular (1 - a = 0)
    r0 = np.linspace(args.r0_min, args.r0_max, args.nr)
    X = np.array(list(pool.map(_row, [(args, a, v) for v in r0])))          # (nr, na)
    a_s = np.linspace(args.a_min, min(args.a_max, 0.999), args.ns)
    S = np.array(list(pool.map(_row, [(args, a_s, v) for v in args.slices])))

    a_min = args.r / (1 - args.eps - args.dH)
    af = np.linspace(a_min * 1.0005, min(args.a_max, 0.999), 2001)
    r_n = k_inv_a(args, af) / sigma_n(args, af)
    r_full = k_inv_a(args, af) / k_cpx(af / args.r, args.eps, args.dH, args.r)
    # ridge: a of maximal x_1* at each R_0, only where the peak lies inside regime III
    # (rows at R_0 < 1 are flat at eps/r, so their argmax is round-off noise)
    ridge = np.array([a[np.nanargmax(row)] if 0.05 < np.nanmax(row) < 0.995 else np.nan for row in X])
    for v, row in zip(args.slices, S):
        i = np.nanargmax(row)
        print(f"R_0={v:.2f}: max x_1*={row[i]:.3f} at a={a_s[i]:.3f};  x_1*(a=1)={row[-1]:.3f}")
    print(f"a_min = r/(1-eps-dH) = {a_min:.4f};  R_full minimum {np.nanmin(r_full):.3f} at a={af[np.nanargmin(r_full)]:.3f}")

    q = 1 / args.r                                   # plotted against a/r
    ar, ar_s, ar_f, ar_min = a * q, a_s * q, af * q, a_min * q

    V = pf.use("aps", **{"xtick.direction": "out", "ytick.direction": "out"})
    fig, (ax, bx) = pf.subplots(2, 1, width="single", height=4.0, venue=V, sharex=True,
                                gridspec_kw={"height_ratios": [1.2, 1]})
    for a_ in (ax, bx):
        a_.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        a_.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        a_.tick_params(which="both", direction="out", top=False, right=False)
        a_.spines["top"].set_visible(False)
        a_.spines["right"].set_visible(False)

    # (a) map of x_1* in the (a/r, R_0) plane
    cm, norm = seq_cmap(args.cmap), mpl.colors.Normalize(0, 1)
    lo, hi = overlay(args.cmap)
    m = ax.pcolormesh(ar, r0, X, cmap=cm, norm=norm, rasterized=True, shading="auto")
    ax.axhline(1.0, color=lo, lw=0.9, zorder=3)
    ax.plot(ar_f, r_n, color=lo, lw=0.9, zorder=3)
    ax.plot(ar_f, r_full, color="white", lw=0.9, zorder=3)
    ax.plot(ridge * q, r0, color=lo, lw=0.8, ls=(0, (1, 1.5)), zorder=3)
    ax.axvline(ar_min, color=lo, lw=0.5, ls=(0, (1, 1.5)), zorder=3)
    for name, xy, col in (("I", (5.5, 0.9), lo), ("II", (0.6, 1.6), lo),
                          ("III", (6.2, 1.85), lo), ("IV", (3.3, 2.02), hi)):
        ax.text(*xy, name, color=col, fontsize=V.base, ha="center", va="center", zorder=5)
    ax.text(2.05, 1.065, r"$R_n$", color=lo, fontsize=V.base - 1, ha="right", va="center", zorder=5)
    ax.text(5.0, 1.105, r"peak $x_1^*$", color=lo, fontsize=V.base - 1, ha="left", va="bottom", zorder=5)
    ax.set_ylim(args.r0_min, args.r0_max)
    ax.set_ylabel(r"$R_0 = S(0)/\kappa$")
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.4))
    cb = pf.colorbar(m, ax, label=r"complex fraction $x_1^*$", ticks=[0, 0.25, 0.5, 0.75, 1])
    cb.ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    for v in args.slices:                                     # where the slices of (b) are taken
        ax.plot([9.65, ar[-1]], [v, v], color=lo, lw=1.0, zorder=4)
        ax.text(9.55, v - 0.012, rf"$R_0 = {v:g}$", color=lo, fontsize=V.base - 2, ha="right", va="top",
                zorder=5)

    # (b) slices at fixed R_0
    bx.axvline(ar_min, color="0.55", lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    bx.text(ar_min - 0.12, 0.55, r"$\Sigma_n \to 0$", color=INK, fontsize=V.base - 1, ha="right", va="center",
            rotation=90)
    for v, row in zip(args.slices, S):
        pts = np.column_stack([ar_s, row])[:, None, :]
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=cm, norm=norm, linewidths=1.6, capstyle="round", zorder=3)
        lc.set_array(0.5 * (row[:-1] + row[1:]))
        bx.add_collection(lc)
    bx.set_xlim(args.a_min * q, args.a_max * q)
    bx.set_ylim(-0.04, 1.08)
    bx.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.25))
    bx.xaxis.set_major_locator(mpl.ticker.MultipleLocator(2))
    bx.set_xlabel(r"shielding-to-cost ratio $a/r$")
    bx.set_ylabel(r"complex fraction $x_1^*$")
    for v, row in zip(args.slices, S):                       # after the limits: rotation follows the slope
        pf.label_curve(bx, ar_s, row, rf"$R_0 = {v:g}$", at=0.43, offset_pt=(0, 3), fontsize=V.base - 1)

    # fixed parameters, as a small table in the free space right of (b), under the colour bar
    rows = [("cost", rf"$r = {args.r:g}$"),
            ("mutation", rf"$\epsilon = 10^{{{int(round(np.log10(args.eps)))}}}$"),
            ("host loss", rf"$\delta_H = {args.dH:g}$")]
    tax = bx.inset_axes([1.05, 0.0, 0.25, 1.0])
    tax.set_in_layout(False)                     # do not let it squeeze the panels
    tax.set_axis_off()
    tax.set_xlim(0, 1)
    tax.set_ylim(0, 1)
    heavy = dict(color=INK, lw=0.7, clip_on=False, solid_capstyle="butt")
    light = dict(color="0.6", lw=0.4, clip_on=False, solid_capstyle="butt")
    tax.plot([0, 1], [1, 1], **heavy)
    tax.text(0.5, 0.955, "fixed", fontsize=V.base - 1, ha="center", va="top", color=INK)
    tax.plot([0, 1], [0.865, 0.865], **light)
    ys = np.linspace(0.72, 0.16, len(rows))      # block centres: descriptor just above, value just below
    for y, (what, val) in zip(ys, rows):
        tax.text(0.5, y + 0.008, what, fontsize=V.base - 2.5, ha="center", va="bottom", color="0.45")
        tax.text(0.5, y - 0.008, val, fontsize=V.base - 1, ha="center", va="top", color=INK)
    tax.plot([0, 1], [0, 0], **heavy)

    pf.panel_labels([ax, bx], venue=V)
    return fig, V


def main():
    args = parse()
    with ProcessPoolExecutor() as pool:
        fig, V = figure(args, pool)
    stem = STEM + ("" if args.cmap == "batlow" else f"_{args.cmap}")
    pf.save(fig, HERE / stem, venue=V, formats=("pdf",), dpi=600)
    pf.save(fig, HERE / stem, venue=V, formats=("png",), png_dpi=300, check_rules=False)
    print(f"saved {stem}.pdf, {stem}.png")


if __name__ == "__main__":
    main()
