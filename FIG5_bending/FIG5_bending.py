"""Figure 5 of the paper: the stationary complexity distribution for the four curvature combinations of the
replication and infection schedules, on a 25-class ladder (C = 24).

Model: the complexity ladder of ../FIG4_distribution (classes c = 0..C, mutation at birth eps Z H_{c-1},
Z = 1 - sum_c H_c, parasites dP/dt = P [beta sum_c alpha_c H_c - gamma], kappa = gamma / beta), with curved
schedules, rho_c and alpha_c each bent by its own curvature:

    rho_c   = 1 - R [1 - phi(z_rho,   c/C)]        rho_0 = alpha_0 = 1
    alpha_c = 1 - A [1 - phi(z_alpha, c/C)]        rho_C = 1 - R, alpha_C = 1 - A
    phi_z(u) = (e^{-z u} - e^{-z}) / (1 - e^{-z}),   phi_z(0) = 1, phi_z(1) = 0,

so z > 0 makes the schedule convex in c (most of the drop in the first classes), z < 0 concave (held near basal,
dropping near the top). Here |z| = 3, R = 0.2, A = 0.8, eps = 1e-3, dH = 0.1, beta = 1.

x_c* = H_c*/Sigma* over (R0, c) from long ODE runs (t = 2e6, log variables), swept up in R0 with warm starts;
every point is also run from a 'complex' initial state and the largest difference in x is reported, to catch
bistability. One heatmap per case (log colour scale; x_c* = 0 white); in the bottom-right corner of each, a
cartoon of the two schedules (rate against class c, from the basal rate at c = 0 to the top-class rate at C).

The sweep is cached in data/shapes_C24_eps1e-3_z3.npz; the script redraws from the cache when it exists and
recomputes otherwise (--recompute forces it).

Moved from mutation_capacity_ladder/fig_ladder_fig5.py (with the sweep of fig_ladder_shapes.py and the model of
ladder.py and shapes.py inlined, as far as used). Writes FIG5_bending.pdf and FIG5_bending.png next to this script.

Example, from paper_code/:
    uv run FIG5_bending/FIG5_bending.py
    uv run FIG5_bending/FIG5_bending.py --recompute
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
sys.path.insert(0, str(HERE.parent))    # pubfig.py

import pubfig as pf                     # noqa: E402

STEM = "FIG5_bending"
CASES = (  # (key, sign of z_rho, sign of z_alpha)
    ("vv", +1, +1),
    ("cc", -1, -1),
    ("vc", +1, -1),
    ("cv", -1, +1),
)
TITLES = {"vv": r"$\rho$ convex, $\alpha$ convex", "cc": r"$\rho$ concave, $\alpha$ concave",
          "vc": r"$\rho$ convex, $\alpha$ concave", "cv": r"$\rho$ concave, $\alpha$ convex"}
RHO_COL, ALPHA_COL = "#0072B2", "#CC79A7"   # Okabe-Ito blue / reddish purple
DASH = 2.5                                   # dash = gap, in units of the line width
FLOOR = 1e-6                     # bottom of the colour scale; x_c* below it takes the bottom colour, x_c* = 0 is white


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--C", type=int, default=24, help="top class; C + 1 classes")
    ap.add_argument("--z", type=float, default=3.0, help="|curvature| of both schedules")
    ap.add_argument("--R", type=float, default=0.2, help="total cost rho_0 - rho_C")
    ap.add_argument("--A", type=float, default=0.8, help="total shielding alpha_0 - alpha_C")
    ap.add_argument("--dH", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--r0-min", type=float, default=1.0)
    ap.add_argument("--r0-max", type=float, default=10.0)
    ap.add_argument("--n", type=int, default=90, help="R0 grid points (log spaced)")
    ap.add_argument("--t-max", type=float, default=2e6)
    ap.add_argument("--columns", type=int, default=1, choices=(1, 2), help="1: single column, 4 x 1; 2: 2 x 2")
    ap.add_argument("--inset", type=float, nargs=4, default=None,
                    help="cartoon position in axes fraction: x0 y0 w h")
    ap.add_argument("--height", type=float, default=None, help="figure height, inches")
    ap.add_argument("--recompute", action="store_true", help="recompute the sweep even if cached in data/")
    return ap.parse_args()


# =========================================================================== model
def phi(z: float, u):
    """Curvature family phi_z(u); linear 1 - u at z = 0."""
    u = np.asarray(u, float)
    if abs(z) < 1e-9:
        return 1.0 - u
    return (np.exp(-z * u) - np.exp(-z)) / (1.0 - np.exp(-z))


@dataclass(frozen=True)
class Shaped:
    eps: float = 1e-3       # complexification rate c -> c+1
    dH: float = 0.1         # host decay delta
    beta: float = 1.0       # parasite burst size
    kappa: float = 0.5      # K = gamma / beta
    C: int = 24             # top class
    R: float = 0.2          # total replication cost, rho_0 - rho_C
    A: float = 0.8          # total shielding, alpha_0 - alpha_C
    z_rho: float = 0.0      # curvature of rho_c (> 0 convex, < 0 concave)
    z_alpha: float = 0.0    # curvature of alpha_c

    def with_(self, **kw) -> "Shaped":
        return replace(self, **kw)

    @property
    def gamma(self) -> float:
        return self.kappa * self.beta

    def rates(self):
        u = np.arange(self.C + 1) / self.C
        rho = 1.0 - self.R * (1.0 - phi(self.z_rho, u))
        alpha = 1.0 - self.A * (1.0 - phi(self.z_alpha, u))
        out = np.full(self.C + 1, self.eps)
        out[-1] = 0.0                                  # no mutation above C
        return rho, alpha, out


def parasite_free(p: Shaped):
    """Exact parasite-free steady state (H_c, Z), with simple hosts present.

    H0 pins Z = dH / (1 - eps); a bulk class then grows at (rho_c - 1) Z per capita, so
    H_c / H_{c-1} = eps / (1 - rho_c), and the top class (no outflow) has eps / (1 - rho_C - eps).
    """
    rho, _, _ = p.rates()
    Z = p.dH / (1.0 - p.eps)
    ratio = p.eps / (1.0 - rho[1:])
    ratio[-1] = p.eps / (1.0 - rho[-1] - p.eps)
    w = np.r_[1.0, np.cumprod(ratio)]
    return (1.0 - Z) * w / w.sum(), Z


def r0(p: Shaped) -> float:
    """Parasite basic reproduction number in the parasite-free state, beta sum_c alpha_c H_c / gamma."""
    H, _ = parasite_free(p)
    _, alpha, _ = p.rates()
    return p.beta * (alpha @ H) / p.gamma


def rhs_log(t, u, p: Shaped, rates):
    """Per-capita rates in log variables u = log(H_0..H_C, P): rare classes keep their relative precision."""
    rho, alpha, out = rates
    H, P = np.exp(np.minimum(u[:-1], 50.0)), np.exp(min(u[-1], 50.0))
    Z = 1.0 - H.sum()
    f = np.empty_like(u)
    f[:-1] = (rho - out) * Z - p.dH - alpha * P
    f[1:-1] += p.eps * Z * np.exp(np.clip(u[:-2] - u[1:-1], -700.0, 700.0))   # inflow from c-1, per capita
    f[-1] = p.beta * alpha @ H - p.gamma
    return f


def jac_log(t, u, p: Shaped, rates):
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


def initial(p: Shaped, kind: str):
    """'simple': hosts at H0 with a Poisson(eps/0.05) tail (r = 0.05, the step cost of the linear ladder this
    start was written for); 'complex': hosts spread over the upper half of the ladder. Both with a few parasites."""
    c = np.arange(p.C + 1)
    if kind == "simple":
        lam = p.eps / 0.05
        w = np.exp(-lam + c * np.log(lam) - np.cumsum(np.r_[0, np.log(c[1:])]))
    else:
        w = np.where(c >= p.C // 2, 1.0, 1e-3)
    H = 0.5 * w / w.sum()
    return np.r_[np.log(np.maximum(H, 1e-300)), np.log(0.05)]


LOG_FLOOR = np.log(1e-8)      # warm starts lift every class and P to at least this, so all can invade


def settle_once(p: Shaped, kind, t_max, u0, rtol=1e-6, atol=1e-8, ftol=1e-4):
    """log state at t_max, from initial(p, kind) or from the log state u0 (floored at LOG_FLOOR), and whether it is
    stationary: per-capita rates of the classes above 1e-8 and of P below ftol."""
    rates = p.rates()
    y0 = initial(p, kind) if u0 is None else np.maximum(u0, LOG_FLOOR)
    sol = solve_ivp(rhs_log, (0.0, t_max), y0, args=(p, rates), jac=jac_log,
                    method="LSODA", rtol=rtol, atol=atol, t_eval=[t_max])
    if sol.status != 0 or not np.isfinite(sol.y).all():
        return np.full(p.C + 2, np.nan), False
    u = sol.y[:, -1]
    f = rhs_log(0, u, p, rates)
    big = u > np.log(1e-8)
    return u, bool(np.all(np.abs(f[big]) < ftol))


def settle(p, kind, t_max, u0=None):
    """settle_once, retried at tighter tolerances when LSODA fails (it can, near the pile-up)."""
    u, ok = settle_once(p, kind, t_max, u0)
    if np.isnan(u).any():
        u, ok = settle_once(p, kind, t_max, u0, rtol=1e-8, atol=1e-10)
    return u, ok


# =========================================================================== sweep
def model(args, sr, sa):
    return Shaped(eps=args.eps, C=args.C, dH=args.dH, beta=args.beta, R=args.R, A=args.A,
                  z_rho=sr * args.z, z_alpha=sa * args.z)


def fractions(u):
    H = np.exp(u[:-1])
    return H / H.sum(), H.sum(), np.exp(u[-1])


def sweep(job):
    """Warm-started sweep in R0 for one case, plus cold 'complex' starts at every point."""
    args, sr, sa, R0s = job
    base = model(args, sr, sa)
    R00 = r0(base.with_(kappa=1.0))                 # R0 at kappa = 1, so kappa = R00 / R0
    n, m = len(R0s), args.C + 1
    X, Sig, P, ok, dx = np.full((n, m), np.nan), np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool), np.zeros(n)
    u = None
    for i, R0 in enumerate(R0s):
        p = base.with_(kappa=R00 / R0)
        u, ok[i] = settle(p, "simple", args.t_max, u0=u)
        X[i], Sig[i], P[i] = fractions(u)
        uc, _ = settle(p, "complex", args.t_max)
        dx[i] = np.abs(fractions(uc)[0] - X[i]).max()
    return X, Sig, P, ok, dx


def compute(args):
    R0s = np.geomspace(args.r0_min, args.r0_max, args.n)
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(sweep, [(args, sr, sa, R0s) for _, sr, sa in CASES]))
    out = {"R0": R0s}
    for (key, *_), g in zip(CASES, res):
        for name, arr in zip(("X", "Sig", "P", "ok", "dx"), g):
            out[f"{key}_{name}"] = arr
    return out


def report(D):
    for key, *_ in CASES:
        print(f"{TITLES[key].replace('$', '').replace(chr(92), '')}: stationary {D[key + '_ok'].sum()}/{len(D['R0'])}"
              f",  max |x_simple - x_complex| = {D[key + '_dx'].max():.1e}")


# =========================================================================== figure
def edges_r(R0):
    lr = np.log(R0)
    return np.exp(np.r_[lr[0] - (lr[1] - lr[0]) / 2, (lr[1:] + lr[:-1]) / 2, lr[-1] + (lr[1] - lr[0]) / 2])


def r0_axis(axis, edges):
    axis.set_ticks([t for t in (1, 2, 5, 10) if edges[0] <= t <= edges[-1]])
    axis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    axis.set_minor_formatter(mpl.ticker.NullFormatter())


def density_map(ax, x_edges, y_edges, Z, lo=0.10, hi=0.92):
    """x_c* on a log scale with the part [lo, hi] of ColorBrewer YlGnBu: pale yellow-green = rare (FLOOR), through
    teal to deep blue = common (1); classes below FLOOR take the bottom colour, and only absent classes
    (x_c* = 0) are white."""
    cm = mpl.colors.ListedColormap(mpl.colormaps["YlGnBu"](np.linspace(lo, hi, 256)))
    cm.set_under(cm(0.0))
    cm.set_bad("white")
    Z = np.asarray(Z, float)
    Z = np.where(Z > 0, Z, np.nan)                            # absent classes -> white
    return ax.pcolormesh(x_edges, y_edges, np.minimum(Z, 1.0), cmap=cm, norm=mpl.colors.LogNorm(FLOOR, 1.0),
                         rasterized=True)


def cartoon(ax, z_rho, z_alpha, box, fs):
    """Schedules as a small sketch: rate (up) against class c (right), axes as arrows, curves labelled."""
    ix = ax.inset_axes(box)
    ix.set_facecolor("none")                                  # only the rounded box is white
    for sp in ix.spines.values():
        sp.set_visible(False)
    ix.set_xticks([])
    ix.set_yticks([])
    ix.set_xlim(-0.12, 1.12)
    ix.set_ylim(-0.12, 1.22)
    ix.add_patch(mpl.patches.FancyBboxPatch((-0.1, -0.1), 1.2, 1.3, boxstyle="round,pad=0,rounding_size=0.08",
                                            fc="white", ec=pf.INK, lw=0.6, zorder=0))
    arrow = dict(arrowstyle="-|>", lw=0.7, color=pf.INK, mutation_scale=6, shrinkA=0, shrinkB=0)
    ix.annotate("", xy=(1.02, 0.0), xytext=(0.0, 0.0), arrowprops=arrow)
    ix.annotate("", xy=(0.0, 1.1), xytext=(0.0, 0.0), arrowprops=arrow)
    ix.text(1.02, 0.04, r"$c$", ha="right", va="bottom", fontsize=fs)            # above the axis, past the curves
    ix.text(0.06, 1.13, "rate", ha="left", va="top", fontsize=fs - 0.5)
    u = np.linspace(0, 1, 200)
    for z, col, dash in ((z_rho, RHO_COL, 0), (z_alpha, ALPHA_COL, DASH)):
        y = 0.8 * phi(z, u)                                   # leave the top for the axis label
        ix.plot(0.86 * u, y, color=col, lw=1.8, solid_capstyle="round",       # end short of the arrow tip
                ls=(dash, (DASH, DASH)) if z_rho == z_alpha else "-")
    # coloured relation of the two schedules, as the legend of the sketch
    rel = "=" if z_rho == z_alpha else r"\neq"
    parts = [(r"$\rho_c$", RHO_COL), (rf"${rel}$", pf.INK), (r"$\alpha_c$", ALPHA_COL)]
    pack = mpl.offsetbox.HPacker(children=[mpl.offsetbox.TextArea(t, textprops=dict(color=c, fontsize=fs + 1))
                                           for t, c in parts], align="baseline", pad=0, sep=1.5)
    ab = mpl.offsetbox.AnchoredOffsetbox(loc="lower center", child=pack, frameon=True, pad=0.15, borderpad=0.3,
                                         bbox_to_anchor=(0.5, 1.0), bbox_transform=ix.transAxes)   # above the sketch
    ab.patch.set_boxstyle("round,pad=0.1,rounding_size=0.25")
    ab.patch.set(facecolor="white", edgecolor=pf.INK, linewidth=0.6)
    ix.add_artist(ab)
    return ix


def figure(args, D):
    V = pf.use("aps", **{"xtick.direction": "out", "ytick.direction": "out"})
    one = args.columns == 1
    shape = (4, 1) if one else (2, 2)
    fig, axs = pf.subplots(*shape, width="single" if one else "double", height=args.height or (6.4 if one else 3.6),
                           venue=V, sharex=True, sharey=True, squeeze=False)
    R0 = D["R0"]
    edges_c, er = np.arange(args.C + 2) - 0.5, edges_r(R0)
    fs = V.base - 1.5 if one else V.base - 1
    box = args.inset if args.inset else ([0.76, 0.06, 0.22, 0.50] if one else [0.735, 0.05, 0.245, 0.44])
    for ax, (key, sr, sa) in zip(axs.ravel(), CASES):
        mesh = density_map(ax, er, edges_c, D[key + "_X"].T)
        ax.set_title(TITLES[key], pad=3)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.8)
        cartoon(ax, sr * args.z, sa * args.z, box, fs)
    for ax in axs[:, 0]:
        ax.set_ylabel(r"class $c$" if one else r"complexity class $c$")
    for ax in axs[-1]:
        ax.set_xlabel(r"parasite reproductive number $R_0$")
    a0 = axs[0, 0]
    a0.set_xscale("log")
    a0.set_xlim(er[0], er[-1])
    r0_axis(a0.xaxis, er)
    a0.set_ylim(-0.5, args.C + 0.5)
    a0.set_yticks([0, 12, 24] if one else [0, 6, 12, 18, 24])
    ticks = [10.0 ** k for k in range(int(np.log10(FLOOR)), 1, 2)]
    labels = [rf"$10^{{{int(np.log10(t))}}}$" if t < 1 else r"$1$" for t in ticks]
    if one:                                                   # horizontal colour bar on top, keeps the full width
        cb = fig.colorbar(mesh, ax=list(axs.ravel()), location="top", ticks=ticks, extend="min", extendfrac=0.05,
                          fraction=0.025, pad=0.02, aspect=35)
        cb.set_label(r"class density $x_c^*$")
        cb.ax.set_xticklabels(labels)
    else:
        cb = pf.colorbar(mesh, list(axs.ravel()), label=r"class density $x_c^*$", ticks=ticks, width=0.03,
                         extend="min", extendfrac=0.08)
        cb.ax.set_yticklabels(labels)
    cb.ax.minorticks_off()
    pf.panel_labels(list(axs.ravel()), venue=V)
    return fig, V


def main():
    args = parse()
    data = HERE / "data" / f"shapes_C{args.C}_eps{args.eps:.0e}_z{args.z:g}".replace("e-0", "e-").replace(".", "p")
    data = data.with_suffix(".npz")
    if data.exists() and not args.recompute:
        D = dict(np.load(data))
    else:
        print("computing the sweep ...")
        D = compute(args)
        data.parent.mkdir(exist_ok=True)
        np.savez_compressed(data, **D)
    report(D)
    fig, V = figure(args, D)
    pf.save(fig, HERE / STEM, venue=V, formats=("pdf",), dpi=600)
    pf.save(fig, HERE / STEM, venue=V, formats=("png",), png_dpi=300, check_rules=False)
    print(f"saved {STEM}.pdf, {STEM}.png")


if __name__ == "__main__":
    main()
