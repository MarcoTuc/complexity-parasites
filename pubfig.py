"""pubfig: publication-figure helpers for matplotlib (nonlinear dynamics, math-bio).

Import it next to your plotting script (or add this folder to sys.path) and use

    import pubfig as pf
    V = pf.use("aps")                        # journal preset: rcParams, fonts, sizes
    fig, ax = pf.subplots(1, 1, width="single")
    ...
    pf.save(fig, "figs/phase_portrait", venue=V)   # exact-size PDF + PNG preview + QA report

Everything is plain matplotlib underneath; nothing here is required to be used, the
functions encode the rules in SKILL.md so they do not have to be remembered.
Only dependencies: numpy, matplotlib. Optional: cmcrameri (Scientific colour maps),
scienceplots (not needed), a LaTeX install (only if use(..., latex=True)).

Command line:
    python pubfig.py preview FIG.png            # CVD + greyscale simulation next to the file
    python pubfig.py pdfinfo FIG.pdf            # page size in cm/in and embedded-font check
"""
from __future__ import annotations

import logging
import math
import re
import shutil
import sys
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import ScaledTranslation

logging.getLogger("fontTools").setLevel(logging.ERROR)   # Type 42 embedding of cmr10 logs timestamp noise

CM = 1 / 2.54                 # inches per cm
PT = 1 / 72.27                # inches per TeX point (LaTeX \columnwidth is in these)
GOLDEN = (5 ** 0.5 - 1) / 2   # height / width of a single panel by default

# --------------------------------------------------------------------------- venues
# Numbers come from the publishers' author guidelines (see references/journal-specs.md).
# Widths in inches. Font sizes in pt at FINAL size (figures are never rescaled later).
# base/tick are set to the manuscript's body/caption text size (revtex 10 pt), NOT to the journal's
# legal minimum: a figure designed at the floor is readable in principle and unreadable in practice.
# min_font is the floor the checker enforces; max_font the cap where a journal states one.


@dataclass(frozen=True)
class Venue:
    name: str
    single: float            # one-column width
    onehalf: float | None    # 1.5-column width, None if the journal has no such slot
    double: float            # full-width
    max_height: float        # tallest allowed/recommended figure
    font: str                # "serif-cm" (Computer Modern, matches LaTeX text) or "sans" (Helvetica/Arial)
    base: float              # axis labels, legend, annotations
    tick: float              # tick labels
    panel: float             # panel letters
    panel_fmt: str           # "(a)", "a", "A", "(A)"
    min_lw: float            # minimum line weight in pt
    min_font: float          # smallest allowed text in pt
    max_font: float          # largest allowed text in pt (12 if unspecified)
    formats: tuple[str, ...] # what to hand to the journal
    notes: str = ""

    def width(self, which) -> float:
        """Width in inches from "single" | "1.5" | "double" | float inches | (value, "cm"|"pt")."""
        if isinstance(which, tuple):
            value, unit = which
            return value * {"cm": CM, "pt": PT, "in": 1.0, "mm": CM / 10}[unit]
        if isinstance(which, (int, float)):
            return float(which)
        key = {"single": "single", "1": "single", "one": "single",
               "1.5": "onehalf", "onehalf": "onehalf", "double": "double", "2": "double",
               "two": "double", "full": "double"}[str(which)]
        w = getattr(self, key)
        if w is None:
            raise ValueError(f"{self.name} has no {which} column width; use 'single' or 'double'")
        return w


VENUES: dict[str, Venue] = {
    # APS: PRL, PRE, PRX, PR Research ... (revtex). 8.6 cm column, >=0.18 mm (0.5 pt) lines,
    # lettering >=2 mm on the page (~8 pt digits), >=600 dpi for raster. Panels "(a)".
    "aps": Venue("aps", 8.6 * CM, 5.5, 17.8 * CM, 9.0, "serif-cm", 10, 9, 10, "(a)",
                 0.5, 7, 12, ("pdf",),
                 "APS lettering >= 2 mm high is the floor (8 pt digits); figure text at the 10 pt body size reads well. "
                 "Explanatory text belongs in the caption, not on the figure. Units as 'R (10^3 Ohm)'."),
    # PNAS: 8.7 / 11.4 / 17.8 cm, max height 22.5 cm, text 6-8 pt (>=6 after reduction, <=12), same font in all figures.
    "pnas": Venue("pnas", 8.7 * CM, 11.4 * CM, 17.8 * CM, 22.5 * CM, "sans", 8, 7.5, 9, "A",
                  0.5, 6, 12, ("pdf", "eps"),
                  "Vector preferred (EPS/PDF, fonts embedded); raster tiers 1200/600/300 ppi; RGB only; "
                  "no pattern fills (use solid fills differing by >=20% grey)."),
    # Nature portfolio: 89 mm single, 120/136 mm 1.5-col, 183 mm double, depth <= 170 mm (247 mm page),
    # text 5-7 pt, panel letters 8 pt bold lowercase. Nature Communications: 88 / 180 mm, text 5-8 pt.
    "nature": Venue("nature", 89 / 10 * CM, 120 / 10 * CM, 183 / 10 * CM, 170 / 10 * CM, "sans", 7, 6, 8, "a",
                    0.5, 5, 7, ("pdf", "eps"),
                    "All text 5-7 pt; panel letters 8 pt bold upright lowercase; no coloured text (use keys); "
                    "axis lines and ticks must be present; units in parentheses; RGB."),
    "ncomms": Venue("ncomms", 88 / 10 * CM, 120 / 10 * CM, 180 / 10 * CM, 170 / 10 * CM, "sans", 7, 6, 8, "a",
                    0.5, 5, 8, ("pdf", "eps"),
                    "Nature Communications: 88 / 180 mm; 'optimum font size is between 5pt and 8pt'; Arial/Helvetica "
                    "in all figures; RGB, >= 300 dpi (>= 1040 px single, 2080 px double); avoid rainbow scales."),
    # PLOS (Comp Biol etc.): width 6.68-19.05 cm, height <= 22.23 cm, Arial/Times/Symbol 8-12 pt, TIFF or EPS only.
    "plos": Venue("plos", 8.3 * CM, 13.2 * CM, 19.05 * CM, 22.23 * CM, "sans", 10, 9, 11, "A",
                  0.5, 8, 12, ("eps", "tiff"),
                  "TIFF or EPS only, fonts embedded or outlined; 300-600 dpi TIFF; RGB 8-bit; <=10 MB; "
                  "a figure meant to sit in a text column should be <= 13.2 cm wide."),
    # Elsevier (Physica D, J. Theor. Biol.): 90 / 140 / 190 mm (min 30 mm); text 7 pt (>= 6 pt sub/superscripts);
    # EPS line weights 0.10-1.5 pt; TIFF 1000 dpi line art (1200 if very fine), 500 combination, 300 halftone.
    "elsevier": Venue("elsevier", 90 / 10 * CM, 140 / 10 * CM, 190 / 10 * CM, 240 / 10 * CM, "serif-cm", 9, 8, 10, "(a)",
                      0.5, 6, 12, ("pdf", "eps", "tiff"),
                      "Elsevier artwork guide: widths 90/140/190 mm; 'finished, printed size of 7 pt for normal text'; "
                      "fonts Arial/Helvetica, Times, Courier, Symbol, embedded; EPS or TIFF (1000/500/300 dpi); RGB. "
                      "Check the journal's own Guide for Authors for overrides."),
    # Springer (Bull. Math. Biol.): 39 / 84 / 129 / 174 mm, height <= 234 mm, lettering 2-3 mm (8-12 pt),
    # lines >= 0.1 mm (0.3 pt), Helvetica/Arial, 1200/600/300 dpi, panels lowercase a, b, c.
    "springer": Venue("springer", 84 / 10 * CM, 129 / 10 * CM, 174 / 10 * CM, 234 / 10 * CM, "sans", 10, 9, 10, "a",
                      0.5, 7, 12, ("pdf", "eps", "tiff"),
                      "Springer: lettering 2-3 mm (8-12 pt) uniform; 'best to use Helvetica or Arial'; lines >= 0.1 mm "
                      "(0.3 pt, use 0.5); fonts must be embedded; RGB 8-bit; 1200/600/300 dpi tiers; a, b, c."),
    # AIP (Chaos): max 3.37 in (8.5 cm) single, 6.69 in (17 cm) double, depth <= 8.25 in; lines >= 0.5 pt;
    # labels >= 8 pt (2.8 mm); line art 600 dpi bitmap, halftone 264, colour 300; (a), (b) panel parts.
    "aip": Venue("aip", 3.37, 5.0, 6.69, 8.25, "serif-cm", 10, 9, 10, "(a)",
                 0.5, 8, 12, ("pdf", "eps", "tiff"),
                 "AIP (Chaos): 'Legends or labels within figures should be a minimum of 8-point type size'; "
                 "'A minimum of 0.5-point width for lines'; formats SVG/EPS/PS/TIFF/PDF/JPEG/PNG only; RGB; "
                 "colour is free online, print is B/W, so every figure must read in greyscale."),
    # eLife: online only; upload >= 10 cm wide (>= 20 cm for full-page figures) at >= 300 dpi; RGB 8-bit; CUD palette recommended.
    "elife": Venue("elife", 10.0 * CM, 15.0 * CM, 20.0 * CM, 25.0 * CM, "sans", 10, 9, 11, "A",
                   0.5, 6, 12, ("pdf", "tiff"),
                   "eLife: 'minimum dpi of 300 and a minimum physical width size of 10cm' (20 cm for full page); "
                   "TIFF/JPG/EPS/AI/PDF; RGB; figure plus legend on one page; no typographic rules, so use 7-8 pt."),
    # SIAM (SIADS): electronic only, colour encouraged but must read in greyscale; EPS/PDF/PNG; no numeric rules.
    # siamart text width is ~5.125 in (verify with \showthe\textwidth in your document).
    "siam": Venue("siam", 2.5, None, 5.125, 8.0, "serif-cm", 10, 9, 10, "(a)",
                  0.5, 7, 12, ("pdf", "eps"),
                  "SIAM: no numeric figure rules; 'consider using colors that will appear as differing shades of gray "
                  "when printed, and minimize use of yellow'; figures inline in the manuscript; EPS/PDF/PNG."),
}
VENUES["prl"] = VENUES["pre"] = VENUES["prx"] = VENUES["aps"]
VENUES["physd"] = VENUES["jtb"] = VENUES["elsevier"]
VENUES["bmb"] = VENUES["springer"]
VENUES["chaos"] = VENUES["aip"]
VENUES["ploscb"] = VENUES["plos"]


def article(columnwidth_pt: float = 345.0, textwidth_pt: float | None = None, font: str = "serif-cm",
            base: float = 10, tick: float = 9, name: str = "article") -> Venue:
    """A venue for your own LaTeX document (thesis, notes, preprint).

    Get the numbers with \\showthe\\columnwidth and \\showthe\\textwidth in the .tex file
    (a4paper article at 11 pt gives ~ 345 pt; revtex two-column gives 246 pt / 510 pt).
    Caption text is usually 1 pt smaller than body text, figure text should match the caption.
    """
    tw = (textwidth_pt or columnwidth_pt) * PT
    return Venue(name, columnwidth_pt * PT, None, tw, 9.0, font, base, tick, base + 1, "(a)",
                 0.5, 7, 12, ("pdf",), "Custom document: widths from \\showthe\\columnwidth / \\textwidth.")


# --------------------------------------------------------------------------- colours
# Qualitative palettes, colour-blind safe. Hex values as published by the authors.
OKABE_ITO = {"orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
             "blue": "#0072B2", "vermilion": "#D55E00", "purple": "#CC79A7", "black": "#000000"}
TOL_BRIGHT = {"blue": "#4477AA", "red": "#EE6677", "green": "#228833", "yellow": "#CCBB44",
              "cyan": "#66CCEE", "purple": "#AA3377", "grey": "#BBBBBB"}
TOL_VIBRANT = {"orange": "#EE7733", "blue": "#0077BB", "cyan": "#33BBEE", "magenta": "#EE3377",
               "red": "#CC3311", "teal": "#009988", "grey": "#BBBBBB"}
TOL_MUTED = {"rose": "#CC6677", "indigo": "#332288", "sand": "#DDCC77", "green": "#117733",
             "cyan": "#88CCEE", "wine": "#882255", "teal": "#44AA99", "olive": "#999933",
             "purple": "#AA4499", "palegrey": "#DDDDDD"}
TOL_HIGH_CONTRAST = {"blue": "#004488", "yellow": "#DDAA33", "red": "#BB5566", "black": "#000000"}
PALETTES = {"okabe-ito": OKABE_ITO, "tol-bright": TOL_BRIGHT, "tol-vibrant": TOL_VIBRANT,
            "tol-muted": TOL_MUTED, "tol-high-contrast": TOL_HIGH_CONTRAST}

# Order recommended by the authors when colours are taken in sequence.
PALETTE_ORDER = {
    "okabe-ito": ["blue", "vermilion", "green", "orange", "skyblue", "purple", "yellow", "black"],
    "tol-bright": ["blue", "red", "green", "yellow", "cyan", "purple", "grey"],
    "tol-vibrant": ["blue", "orange", "cyan", "magenta", "teal", "red", "grey"],
    "tol-muted": ["indigo", "rose", "green", "sand", "cyan", "wine", "teal", "olive", "purple", "palegrey"],
    "tol-high-contrast": ["blue", "yellow", "red", "black"],
}
INK = "#111111"       # near-black for annotations, equilibria, analytic curves
INK2 = "#555555"      # secondary annotations
LINESTYLES = ["-", (0, (4, 1.5)), (0, (1, 1.2)), (0, (4, 1.2, 1, 1.2)), (0, (6, 1.5, 1, 1.5, 1, 1.5))]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]

BAD_CMAPS = {"jet", "rainbow", "gist_rainbow", "hsv", "turbo", "nipy_spectral", "gist_ncar", "prism", "flag",
             "brg", "Spectral", "gnuplot", "gnuplot2", "CMRmap", "cubehelix", "Accent"}


def palette(name: str = "okabe-ito", n: int | None = None) -> list[str]:
    """Hex colours of a safe qualitative palette in the authors' recommended order."""
    pal = PALETTES[name]
    cols = [pal[k] for k in PALETTE_ORDER[name]]
    if n is not None:
        if n > len(cols):
            raise ValueError(f"{name} has {len(cols)} colours; {n} series need small multiples, not more colours")
        cols = cols[:n]
    return cols


def cycle(name: str = "okabe-ito", n: int | None = None, linestyles: bool = False, markers: bool = False):
    """Set axes.prop_cycle to a safe palette, optionally with redundant line styles/markers.

    Redundant encoding (colour + dash pattern or marker) keeps curves distinguishable in
    greyscale print and under colour-vision deficiency.
    """
    from cycler import cycler
    cols = palette(name, n)
    cyc = cycler(color=cols)
    if linestyles:
        cyc += cycler(linestyle=(LINESTYLES * 3)[:len(cols)])
    if markers:
        cyc += cycler(marker=(MARKERS * 3)[:len(cols)])
    mpl.rcParams["axes.prop_cycle"] = cyc
    return cols


def cmap(kind: str = "sequential", name: str | None = None, reverse: bool = False, n: int | None = None):
    """Perceptually uniform, CVD-safe colour map; cmcrameri if installed, matplotlib otherwise.

    kind: "sequential" (batlow / viridis), "sequential-dark" (lajolla / inferno: light background, dark high values),
          "diverging" (vik / RdBu_r), "diverging2" (roma / PuOr), "cyclic" (romaO / twilight),
          "grey" (grayC / Greys). n gives a discrete map with n levels.
    """
    table = {
        "sequential": ("batlow", "viridis"), "sequential-dark": ("lajolla", "inferno"),
        "sequential-blue": ("devon", "Blues"), "sequential-warm": ("bilbao", "YlOrBr"),
        "diverging": ("vik", "RdBu_r"), "diverging2": ("roma", "PuOr"), "diverging3": ("broc", "BrBG"),
        "cyclic": ("romaO", "twilight"), "grey": ("grayC", "Greys"),
    }
    try:
        import cmcrameri.cm as cmc
        cm_name = name or table[kind][0]
        m = getattr(cmc, cm_name, None) or mpl.colormaps[cm_name]
    except ImportError:
        cm_name = name or table[kind][1]
        m = mpl.colormaps[cm_name]
    if reverse:
        m = m.reversed()
    if n is not None:
        m = m.resampled(n)
    return m


# --------------------------------------------------------------------------- style
def _font_available(name: str) -> bool:
    from matplotlib import font_manager as fm
    try:
        fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
        return True
    except ValueError:
        return False


def use(venue: str | Venue = "aps", font: str | None = None, latex: bool = False,
        palette_name: str = "okabe-ito", grid: bool = False, **overrides) -> Venue:
    """Apply a venue's rcParams. Returns the Venue so figsize()/save() can use it.

    font: override the venue's family: "serif-cm" (Computer Modern via cmr10, matches LaTeX text),
          "sans" (Helvetica > Arial > DejaVu Sans, STIX-sans maths), "times" (Times/STIX, for
          journals that typeset in Times), or any installed family name.
    latex: typeset text with a real LaTeX (needs a TeX install; slow but exact font match).
    overrides: any rcParams key, e.g. use("aps", **{"lines.linewidth": 1.2}).
    """
    V = VENUES[venue] if isinstance(venue, str) else venue
    fam = font or V.font
    rc = {
        # geometry
        "figure.figsize": (V.single, V.single * GOLDEN),
        "figure.dpi": 150, "savefig.dpi": 600, "savefig.pad_inches": 0.01,
        "figure.constrained_layout.use": True, "figure.autolayout": False,
        "figure.constrained_layout.w_pad": 0.02, "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.wspace": 0.03, "figure.constrained_layout.hspace": 0.03,
        # text
        "font.size": V.base, "axes.labelsize": V.base, "axes.titlesize": V.base,
        "legend.fontsize": max(V.base - 1, V.min_font), "legend.title_fontsize": max(V.base - 1, V.min_font),
        "xtick.labelsize": V.tick, "ytick.labelsize": V.tick,
        "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
        "axes.formatter.limits": (-3, 4), "axes.formatter.useoffset": False,
        # lines and axes
        "lines.linewidth": 1.0, "lines.markersize": 3.5, "lines.markeredgewidth": 0.6,
        "patch.linewidth": 0.6, "hatch.linewidth": 0.5,
        "axes.linewidth": 0.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": False, "ytick.right": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": grid, "grid.linewidth": 0.4, "grid.color": "#DDDDDD", "grid.alpha": 1.0,
        "axes.axisbelow": True,
        # legend
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.2, "legend.labelspacing": 0.3, "legend.borderaxespad": 0.3,
        # colour
        "image.cmap": "viridis", "axes.prop_cycle": mpl.cycler(color=palette(palette_name)),
        "scatter.edgecolors": "face",
        # export: TrueType (Type 42) fonts, editable text, exact size
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": None,
        "savefig.transparent": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.usetex": False,
    }
    if fam == "serif-cm":
        rc.update({"font.family": "serif", "font.serif": ["cmr10", "CMU Serif", "Latin Modern Roman",
                                                           "STIXGeneral", "DejaVu Serif"],
                   "mathtext.fontset": "cm"})
    elif fam == "sans":
        rc.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans",
                                                                     "Nimbus Sans", "DejaVu Sans"],
                   "mathtext.fontset": "stixsans"})
    elif fam == "times":
        rc.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIX Two Text",
                                                           "Nimbus Roman", "DejaVu Serif"],
                   "mathtext.fontset": "stix"})
    else:
        rc.update({"font.family": fam})
    if latex:
        if not shutil.which("latex"):
            warnings.warn("latex=True but no LaTeX found on PATH; using mathtext instead")
        else:
            rc.update({"text.usetex": True,
                       "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}"
                       + (r"\usepackage{helvet}\usepackage{sansmath}\sansmath" if fam == "sans" else "")})
    rc.update(overrides)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # unknown-font warnings are handled by the fallback list
        mpl.rcParams.update(rc)
    return V


def figsize(width="single", height: float | None = None, aspect: float = GOLDEN, nrows: int = 1, ncols: int = 1,
            venue: Venue | None = None, extra_h: float = 0.0) -> tuple[float, float]:
    """(w, h) in inches: w is the venue's column width, h from a per-panel aspect ratio.

    aspect = panel height / panel width (GOLDEN 0.618 default; 1 for phase planes and heatmaps).
    extra_h: inches to add for a bottom legend or colour bar row. Height is capped at the venue maximum.
    """
    V = venue or VENUES["aps"]
    w = V.width(width)
    if height is None:
        height = aspect * (w / ncols) * nrows + extra_h
    if height > V.max_height:
        warnings.warn(f"height {height:.2f} in exceeds {V.name} maximum {V.max_height:.2f} in; clipping")
        height = V.max_height
    return (w, height)


def subplots(nrows: int = 1, ncols: int = 1, width="single", aspect: float = GOLDEN, venue: Venue | None = None,
             height: float | None = None, extra_h: float = 0.0, **kw):
    """plt.subplots with the figure sized for the venue and constrained layout on.

    Extra keyword arguments go to plt.subplots (sharex, sharey, gridspec_kw={"height_ratios": [2, 1]}, ...);
    give an explicit height= when panels have different aspect ratios.
    """
    kw.setdefault("layout", "constrained")
    fig, axs = plt.subplots(nrows, ncols, figsize=figsize(width, height, aspect, nrows, ncols, venue, extra_h), **kw)
    return fig, axs


# --------------------------------------------------------------------------- annotation helpers
def panel_labels(axs, fmt: str | None = None, venue: Venue | None = None, dx: float | None = None, dy: float = 0.03,
                 size: float | None = None, start: int = 0, inside: bool = False, **kw):
    """Letter the panels: bold, outside the top-left corner, flush with each panel's leftmost element.

    By default the letter's left edge is aligned with the panel's y-axis label (or tick labels, or the
    axes if those are hidden), the way journals set them. dx overrides that with a fixed offset in
    inches from the axes' left edge (negative = leftwards); dy is the gap above the axes in inches.
    inside=True puts the label inside the axes (heatmaps, tight grids). fmt follows the venue:
    "(a)" (APS/Elsevier/AIP), "a" (Nature/Springer), "A" (PNAS/PLOS/eLife).
    """
    V = venue or VENUES["aps"]
    fmt = fmt or V.panel_fmt
    size = size or V.panel
    axs = np.atleast_1d(np.asarray(axs, dtype=object)).ravel()
    fig = axs[0].figure
    if _cm_serif():                       # cmr10 has no bold face; cmb10 is Computer Modern bold
        kw.setdefault("family", "cmb10")
        weight = "normal"
    else:
        weight = "bold"
    if dx is None and not inside:
        fig.canvas.draw()                 # run the layout once so tick labels and y labels have positions
        renderer = fig.canvas.get_renderer()
    out = []
    for i, ax in enumerate(axs):
        letter = chr(ord("a") + start + i)
        if "A" in fmt:
            letter = letter.upper()
        label = fmt.replace("a", letter).replace("A", letter)
        if inside:
            t = ax.text(0.03, 0.96, label, transform=ax.transAxes, ha="left", va="top", fontsize=size,
                        fontweight=weight, gid="pubfig-panel-label", **kw)
        else:
            if dx is None:
                bb = ax.get_tightbbox(renderer)
                off = (bb.x0 - ax.bbox.x0) / fig.dpi if bb is not None else -0.3
            else:
                off = dx
            trans = ax.transAxes + ScaledTranslation(off, dy, fig.dpi_scale_trans)
            t = ax.text(0.0, 1.0, label, transform=trans, ha="left", va="bottom", fontsize=size,
                        fontweight=weight, gid="pubfig-panel-label", **kw)
        out.append(t)
    return out


def _cm_serif() -> bool:
    fam = mpl.rcParams["font.family"]
    fam = fam[0] if isinstance(fam, list) else fam
    return fam == "serif" and mpl.rcParams["font.serif"][:1] == ["cmr10"]


def end_label(ax, line, text: str, pad_pt: float = 3, side: str = "right", color: str | None = None,
              fontsize: float | None = None, **kw):
    """Direct label at the end of a line instead of a legend entry."""
    x, y = line.get_xdata(), line.get_ydata()
    i = -1 if side == "right" else 0
    ha = "left" if side == "right" else "right"
    off = (pad_pt if side == "right" else -pad_pt, 0)
    return ax.annotate(text, (x[i], y[i]), xytext=off, textcoords="offset points", ha=ha, va="center",
                       color=color or line.get_color(), fontsize=fontsize or mpl.rcParams["legend.fontsize"], **kw)


def label_curve(ax, x, y, text: str, at: float = 0.5, offset_pt: tuple[float, float] = (0, 4), rotate: bool = True,
                color: str = INK, va: str = "bottom", fontsize: float | None = None, halo: float | None = None, **kw):
    """Text along a curve (nullcline, bound, separatrix) at fraction `at` of its length.

    Call it after the axis limits and scales are final: the rotation follows the on-screen slope.
    halo: width in pt of a white stroke behind the glyphs so the label reads on heatmap cells of any lightness.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    i = int(at * (len(x) - 1))
    i0, i1 = max(i - 1, 0), min(i + 1, len(x) - 1)
    angle = 0.0
    if rotate:
        p0 = ax.transData.transform((x[i0], y[i0]))
        p1 = ax.transData.transform((x[i1], y[i1]))
        angle = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
        if angle > 90:
            angle -= 180
        elif angle < -90:
            angle += 180
    if halo:
        kw.setdefault("path_effects", _halo(halo))
    return ax.annotate(text, (x[i], y[i]), xytext=offset_pt, textcoords="offset points", rotation=angle,
                       rotation_mode="anchor", ha="center", va=va, color=color,
                       fontsize=fontsize or mpl.rcParams["legend.fontsize"], **kw)


def _halo(width: float = 1.5, color: str = "white"):
    from matplotlib import patheffects
    return [patheffects.withStroke(linewidth=width, foreground=color)]


def region_label(ax, x, y, text: str, color: str = INK, halo: float | None = 1.5, fontsize: float | None = None,
                 transform=None, **kw):
    """Name a region of a parameter plane / heatmap directly on the plot (no legend).

    Ink text with a thin white halo reads on both dark and light cells; set halo=None on plain axes.
    Coordinates are data by default; pass transform=ax.transAxes for axes fractions.
    """
    kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    if halo:
        kw.setdefault("path_effects", _halo(halo))
    return ax.text(x, y, text, color=color, fontsize=fontsize or mpl.rcParams["font.size"],
                   transform=transform or ax.transData, **kw)


def halo_line(ax, x, y, color: str = INK, lw: float | None = None, halo: float = 0.7, **kw):
    """A curve with a white outline, for analytic boundaries drawn over heatmaps."""
    lw = lw or mpl.rcParams["lines.linewidth"]
    return ax.plot(x, y, color=color, lw=lw, path_effects=_halo(lw + 2 * halo), **kw)


def colorbar(mappable, ax, label: str = "", pad: float = 0.02, width: float = 0.04, ticks=None, **kw):
    """Colour bar matching the axes height, thin, with the label on it. Works with constrained layout."""
    fig = ax.figure if not isinstance(ax, (list, np.ndarray)) else np.ravel(ax)[0].figure
    cb = fig.colorbar(mappable, ax=ax, pad=pad, fraction=width, aspect=25, ticks=ticks, **kw)
    cb.outline.set_linewidth(mpl.rcParams["axes.linewidth"])
    cb.ax.tick_params(width=mpl.rcParams["xtick.major.width"], length=mpl.rcParams["xtick.major.size"])
    if label:
        cb.set_label(label)
    return cb


# --------------------------------------------------------------------------- domain helpers
def equilibrium(ax, x, y, kind: str = "stable", size: float = 5.5, color: str = INK, zorder: int = 6, **kw):
    """Fixed-point marker: filled (stable), open (unstable), half-filled (saddle), ring+dot (centre)."""
    base = dict(ms=size, mec=color, mew=0.8, zorder=zorder, ls="none", clip_on=False)
    base.update(kw)
    if kind == "stable":
        return ax.plot(x, y, "o", mfc=color, **base)
    if kind == "unstable":
        return ax.plot(x, y, "o", mfc="white", **base)
    if kind == "saddle":
        return ax.plot(x, y, "o", mfc=color, fillstyle="left", mfcalt="white", **base)
    if kind == "centre":
        a = ax.plot(x, y, "o", mfc="white", **base)
        b = ax.plot(x, y, ".", mfc=color, mec=color, ms=size * 0.45, zorder=zorder + 1)
        return a + b
    raise ValueError(kind)


def branch(ax, p, x, stable, color: str = INK, lw: float | None = None, label_stable: str | None = None,
           label_unstable: str | None = None, **kw):
    """Bifurcation-diagram branch: solid where `stable` is True, dashed where it is False.

    Breaks the line at every stability change so no dashed segment leaks into a solid one.
    """
    p, x, stable = np.asarray(p, float), np.asarray(x, float), np.asarray(stable, bool)
    lw = lw or mpl.rcParams["lines.linewidth"]
    out, first = [], {True: True, False: True}
    edges = np.flatnonzero(np.diff(stable.astype(int))) + 1
    for seg in np.split(np.arange(len(p)), edges):
        if len(seg) == 0:
            continue
        s = bool(stable[seg[0]])
        seg = np.r_[seg, min(seg[-1] + 1, len(p) - 1)]   # overlap by one point so segments join
        lab = (label_stable if s else label_unstable) if first[s] else None
        first[s] = False
        out += ax.plot(p[seg], x[seg], color=color, lw=lw if s else lw * 0.8, ls="-" if s else (0, (3, 1.5)),
                       label=lab, **kw)
    return out


def periodic_branch(ax, p, xmax, xmin=None, stable=None, color: str = INK, size: float = 2.2, connect: bool = True,
                    every: int = 1, **kw):
    """Periodic-orbit branch: max (and min) of the orbit vs parameter, filled dots if stable, open if not.

    connect=True draws a thin line through the branch so it visibly emanates from the Hopf point; `every`
    thins the markers (every n-th point) when the parameter grid is dense.
    """
    p = np.asarray(p, float)
    stable = np.ones_like(p, bool) if stable is None else np.asarray(stable, bool)
    out = []
    for arr in ([xmax] if xmin is None else [xmax, xmin]):
        arr = np.asarray(arr, float)
        if connect:
            out += branch(ax, p, arr, stable, color=color, lw=max(0.7, 0.7 * mpl.rcParams["lines.linewidth"]))
        pp, aa, ss = p[::every], arr[::every], stable[::every]
        out += ax.plot(pp[ss], aa[ss], "o", ms=size, mfc=color, mec=color, mew=0.5, ls="none", **kw)
        out += ax.plot(pp[~ss], aa[~ss], "o", ms=size, mfc="white", mec=color, mew=0.5, ls="none", **kw)
    return out


def flow_arrows(ax, x, y, n: int = 2, color: str | None = None, size: float = 6, at=None, zorder: int = 4):
    """Arrowheads along a trajectory indicating the direction of time (placed by arc length)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    # arc length in display space so arrows are evenly spaced visually
    pts = ax.transData.transform(np.c_[x, y])
    s = np.r_[0, np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))]
    fr = np.asarray(at) if at is not None else (np.arange(1, n + 1) / (n + 1))
    out = []
    for f in fr:
        i = int(np.searchsorted(s, f * s[-1]))
        i = min(max(i, 1), len(x) - 1)
        out.append(ax.annotate("", xy=(x[i], y[i]), xytext=(x[i - 1], y[i - 1]), zorder=zorder,
                               arrowprops=dict(arrowstyle=f"-|>,head_width={size/18:.2f},head_length={size/12:.2f}",
                                               color=color or INK, lw=0, shrinkA=0, shrinkB=0)))
    return out


def ensemble(ax, t, Y, n_show: int = 15, band: str = "quantile", q: tuple[float, float] = (0.1, 0.9),
             color: str | None = None, mean_color: str | None = None, alpha_paths: float = 0.25,
             show_mean: bool = True, label: str | None = None, seed: int = 0, **kw):
    """Stochastic ensemble: a few faint realisations, a shaded band, the mean (or median) on top.

    Y has shape (n_realisations, len(t)). band: "quantile" (q[0]..q[1] quantiles, robust and honest
    about skew), "sd" (mean +/- 1 SD), "sem" (mean +/- 1 SEM; only for the uncertainty of the mean),
    "none". State which one in the caption.
    """
    t, Y = np.asarray(t, float), np.asarray(Y, float)
    color = color or ax._get_lines.get_next_color()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Y), size=min(n_show, len(Y)), replace=False)
    for i in idx:
        ax.plot(t, Y[i], color=color, lw=0.5, alpha=alpha_paths, zorder=2, **kw)
    if band == "quantile":
        lo, hi = np.quantile(Y, q[0], axis=0), np.quantile(Y, q[1], axis=0)
        centre = np.median(Y, axis=0)
    elif band in ("sd", "sem"):
        m, s = Y.mean(0), Y.std(0, ddof=1)
        s = s / np.sqrt(len(Y)) if band == "sem" else s
        lo, hi, centre = m - s, m + s, m
    else:
        lo = hi = None
        centre = Y.mean(0)
    if lo is not None:
        ax.fill_between(t, lo, hi, color=color, alpha=0.18, lw=0, zorder=3)
    if show_mean:
        ax.plot(t, centre, color=mean_color or color, lw=1.4, zorder=5, label=label)
    return centre


def heatmap(ax, x, y, Z, kind: str = "sequential", log: bool = False, center: float | None = None,
            vmin=None, vmax=None, rasterized: bool = True, **kw):
    """pcolormesh with a safe colour map, proper norm, and rasterisation (vector axes, raster cells).

    x, y are the cell edges (len+1) or centres (len); Z is (len(y), len(x)).
    center: diverging map centred on this value (TwoSlopeNorm). log: LogNorm for positive data.
    """
    from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
    Z = np.asarray(Z, float)
    if center is not None:
        kind = "diverging" if kind == "sequential" else kind
        norm = TwoSlopeNorm(center, vmin if vmin is not None else np.nanmin(Z), vmax if vmax is not None else np.nanmax(Z))
    elif log:
        norm = LogNorm(vmin if vmin is not None else np.nanmin(Z[Z > 0]), vmax if vmax is not None else np.nanmax(Z))
    else:
        norm = Normalize(vmin, vmax)
    kw.setdefault("shading", "auto" if len(x) == Z.shape[1] else "flat")
    m = ax.pcolormesh(x, y, Z, cmap=cmap(kind), norm=norm, rasterized=rasterized, **kw)
    return m


# --------------------------------------------------------------------------- QA and export
def check(fig, venue: Venue | None = None, verbose: bool = True) -> list[str]:
    """Inspect a figure for the rules that can be checked mechanically. Returns the warnings."""
    V = venue or VENUES["aps"]
    msgs = []
    w, h = fig.get_size_inches()
    widths = {k: getattr(V, k) for k in ("single", "onehalf", "double") if getattr(V, k)}
    if not any(abs(w - ww) < 0.02 for ww in widths.values()):
        msgs.append(f"width {w:.3f} in ({w/CM:.2f} cm) matches none of {V.name} widths "
                    + ", ".join(f"{k}={v/CM:.1f} cm" for k, v in widths.items()))
    if h > V.max_height + 1e-3:
        msgs.append(f"height {h/CM:.1f} cm exceeds {V.name} maximum {V.max_height/CM:.1f} cm")
    # text sizes and glyph coverage
    cm_font = _cm_serif()
    for t in fig.findobj(mpl.text.Text):
        s = t.get_text().strip()
        if not s or not t.get_visible():
            continue
        fs = t.get_fontsize()
        if cm_font and not t.get_usetex():
            outside = {ch for ch in re.sub(r"\$[^$]*\$", "", s) if ord(ch) > 127}
            if outside:
                msgs.append(f"text {s!r}: {''.join(sorted(outside))!r} not in cmr10 (renders as a box); "
                            "use '-' or mathtext ($-$, $\\geq$, $\\mu$)")
        if fs < V.min_font - 1e-6:
            msgs.append(f"text {s!r} is {fs:.1f} pt < {V.min_font} pt minimum")
        if fs > V.max_font + 1e-6 and t.get_gid() != "pubfig-panel-label":
            msgs.append(f"text {s!r} is {fs:.1f} pt > {V.max_font} pt maximum")
    # line weights (data lines, spines, ticks)
    for ln in fig.findobj(mpl.lines.Line2D):
        if not ln.get_visible() or ln.get_linestyle() in ("None", "none", "", " "):
            continue
        if len(ln.get_xdata()) and ln.get_linewidth() < V.min_lw - 1e-6:
            msgs.append(f"a line has width {ln.get_linewidth():.2f} pt < {V.min_lw} pt minimum")
            break
    for sp in fig.findobj(mpl.spines.Spine):
        if sp.get_visible() and sp.get_linewidth() < V.min_lw - 1e-6:
            msgs.append(f"axis spines are {sp.get_linewidth():.2f} pt < {V.min_lw} pt"); break
    # colour maps
    for art in list(fig.findobj(mpl.collections.Collection)) + list(fig.findobj(mpl.image.AxesImage)):
        cm_ = getattr(art, "cmap", None)
        if cm_ is not None and getattr(cm_, "name", "").replace("_r", "") in BAD_CMAPS and art.get_array() is not None:
            msgs.append(f"colour map {cm_.name!r} is not perceptually uniform / CVD safe; use batlow, viridis, vik ...")
    # axes checks
    for ax in fig.axes:
        if getattr(ax, "_colorbar", None) is not None or not ax.get_visible() or not ax.axison:
            continue
        has_data = bool(ax.lines or ax.collections or ax.images or ax.patches)
        if has_data and not ax.get_xlabel() and ax.get_xticklabels() and ax.xaxis.get_visible() \
                and any(l.get_visible() and l.get_text() for l in ax.get_xticklabels()):
            msgs.append(f"axes {ax.get_title() or fig.axes.index(ax)}: x axis has ticks but no label (units?)")
        if has_data and not ax.get_ylabel() and ax.yaxis.get_visible() \
                and any(l.get_visible() and l.get_text() for l in ax.get_yticklabels()):
            msgs.append(f"axes {ax.get_title() or fig.axes.index(ax)}: y axis has ticks but no label (units?)")
        leg = ax.get_legend()
        if leg is not None and len(leg.get_texts()) > 6:
            msgs.append(f"legend with {len(leg.get_texts())} entries: consider direct labels or small multiples")
        # line colours that collapse under CVD or in greyscale, with no redundant style to rescue them
        lines = [l for l in ax.lines if l.get_visible() and len(l.get_xdata()) > 1 and l.get_label()
                 and not l.get_label().startswith("_")]
        cvd_pairs, grey_pairs = [], []
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                a, b = lines[i], lines[j]
                if _style_key(a) != _style_key(b):
                    continue
                kind = _confusable(a.get_color(), b.get_color())
                if kind == "cvd":
                    cvd_pairs.append((a.get_label(), b.get_label()))
                elif kind == "grey":
                    grey_pairs.append((a.get_label(), b.get_label()))
        if cvd_pairs:
            shown = ", ".join(f"{p!r}/{q!r}" for p, q in cvd_pairs[:4])
            more = f" and {len(cvd_pairs) - 4} more" if len(cvd_pairs) > 4 else ""
            msgs.append(f"lines {shown}{more} are hard to tell apart under deuteranopia/protanopia and share a "
                        "line style; add a dash pattern or marker, or use a safe palette")
        if grey_pairs:
            msgs.append(f"{len(grey_pairs)} line pair(s) have nearly equal lightness (e.g. "
                        f"{grey_pairs[0][0]!r}/{grey_pairs[0][1]!r}); fine in colour, add styles if the journal prints B/W")
    msgs = list(dict.fromkeys(msgs))          # drop duplicates, keep order
    if verbose:
        if msgs:
            print(f"[pubfig] {len(msgs)} issue(s):")
            for m in msgs:
                print("  -", m)
        else:
            print(f"[pubfig] OK: {w/CM:.2f} x {h/CM:.2f} cm, {V.name} rules satisfied")
    return msgs


def save(fig, stem, venue: Venue | None = None, formats=("pdf", "png"), dpi: int = 600, png_dpi: int = 300,
         exact: bool = True, check_rules: bool = True, preview: bool = False, **kw) -> list[Path]:
    """Save at exact figure size (no bbox='tight'), PDF for the paper, PNG to look at.

    exact=False re-enables bbox_inches="tight" (use only for slides/notes; it changes the width).
    preview=True also writes <stem>_cvd.png with deuteranopia/protanopia/greyscale simulations.
    Returns the written paths; the QA messages are left in fig.pubfig_report (empty list when clean).
    """
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    V = venue or VENUES["aps"]
    fig.pubfig_report = check(fig, V) if check_rules else []     # list of strings, empty when clean
    out = []
    for ext in formats:
        p = stem.with_suffix("." + ext)
        opts = dict(dpi=png_dpi if ext in ("png",) else dpi, bbox_inches=None if exact else "tight",
                    pad_inches=mpl.rcParams["savefig.pad_inches"])
        if ext == "tiff":
            opts["pil_kwargs"] = {"compression": "tiff_lzw"}
        opts.update(kw)
        fig.savefig(p, **opts)
        out.append(p)
    if "pdf" in formats:
        info = pdf_info(stem.with_suffix(".pdf"))
        w, h = info["width_cm"], info["height_cm"]
        want = fig.get_size_inches() / CM
        if abs(w - want[0]) > 0.05 or abs(h - want[1]) > 0.05:
            msg = (f"PDF page is {w:.2f} x {h:.2f} cm but figure is {want[0]:.2f} x {want[1]:.2f} cm "
                   "(bbox_inches='tight' or rcParams changed the size)")
            print("[pubfig]", msg); fig.pubfig_report.append(msg)
        if info["type3_fonts"]:
            msg = "PDF contains Type 3 fonts; set pdf.fonttype = 42"
            print("[pubfig]", msg); fig.pubfig_report.append(msg)
    if preview:
        png = next((p for p in out if p.suffix == ".png"), None)
        if png is None:
            png = stem.with_suffix(".png")
            fig.savefig(png, dpi=png_dpi, bbox_inches=None if exact else "tight")
        cvd_preview(png, stem.with_name(stem.name + "_cvd.png"))
    return out


# --------------------------------------------------------------------------- colour-vision simulation
# Machado, Oliveira & Fernandes (2009) dichromacy matrices (severity 1.0), applied in linear RGB.
_CVD = {
    "protanopia": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "deuteranopia": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    "tritanopia": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]),
}


def _to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def simulate(rgb, kind: str = "deuteranopia"):
    """Simulate how sRGB values (…, 3) in [0, 1] look under a colour-vision deficiency or in greyscale."""
    lin = _to_linear(rgb)
    if kind in ("grey", "greyscale", "gray"):
        Y = lin @ np.array([0.2126, 0.7152, 0.0722])
        return _to_srgb(np.stack([Y, Y, Y], axis=-1))
    return _to_srgb(lin @ _CVD[kind].T)


def _style_key(line):
    """Line style identity including custom dash sequences (get_linestyle() collapses them all to '--')."""
    dash = getattr(line, "_unscaled_dash_pattern", None) or getattr(line, "_dash_pattern", None)
    return (line.get_linestyle(), tuple(dash[1]) if dash and dash[1] is not None else None, line.get_marker())


def _confusable(c1, c2, cvd_thresh: float = 0.10, grey_thresh: float = 0.06) -> str | None:
    """"cvd" if two colours nearly coincide under deuteranopia or protanopia, "grey" if only in greyscale, else None.

    Distances are RMS differences of simulated sRGB values; thresholds are calibrated so that the Okabe-Ito and
    Tol bright palettes pass the CVD test and pure red vs pure green of similar lightness fails it.
    """
    a, b = mpl.colors.to_rgb(c1), mpl.colors.to_rgb(c2)
    dist = lambda kind: float(np.sqrt(np.mean((simulate(a, kind) - simulate(b, kind)) ** 2)))
    if min(dist("deuteranopia"), dist("protanopia")) < cvd_thresh:
        return "cvd"
    if dist("grey") < grey_thresh:
        return "grey"
    return None


def cvd_preview(png_path, out_path=None, kinds=("deuteranopia", "protanopia", "grey")) -> Path:
    """Write a 2x2 panel: original, and the image as seen with each deficiency / in greyscale."""
    import matplotlib.image as mpimg
    png_path = Path(png_path)
    img = mpimg.imread(png_path)[..., :3]
    out_path = Path(out_path or png_path.with_name(png_path.stem + "_cvd.png"))
    panels = [("original", img)] + [(k, simulate(img, k)) for k in kinds]
    H, W = img.shape[:2]
    with plt.rc_context({"figure.constrained_layout.use": False}):
        fig, axs = plt.subplots(2, 2, figsize=(2 * W / 150, 2 * H / 150 + 0.4), dpi=150)
        for ax, (name, im) in zip(axs.ravel(), panels):
            ax.imshow(im)
            ax.set_title(name, fontsize=9)
            ax.axis("off")
        fig.subplots_adjust(0.01, 0.01, 0.99, 0.95, 0.02, 0.1)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    print(f"[pubfig] CVD preview -> {out_path}")
    return out_path


def pdf_info(path) -> dict:
    """Page size and font embedding of a PDF without external tools (sufficient for matplotlib output)."""
    data = Path(path).read_bytes()
    m = re.search(rb"/MediaBox\s*\[\s*([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s*\]", data)
    if not m:
        raise ValueError("no MediaBox found")
    x0, y0, x1, y1 = (float(v) for v in m.groups())
    w_in, h_in = (x1 - x0) / 72, (y1 - y0) / 72
    fonts = re.findall(rb"/Subtype\s*/(Type1|TrueType|Type3|Type0)", data)
    return {"width_in": w_in, "height_in": h_in, "width_cm": w_in / CM, "height_cm": h_in / CM,
            "fonts": sorted({f.decode() for f in fonts}),
            "type3_fonts": any(f == b"Type3" for f in fonts),
            "embedded": bool(re.search(rb"/FontFile[23]?", data)) or not fonts}


def _main(argv):
    if len(argv) < 2 or argv[1] not in ("preview", "pdfinfo"):
        print(__doc__)
        return 1
    if argv[1] == "preview":
        for p in argv[2:]:
            cvd_preview(p)
    else:
        for p in argv[2:]:
            i = pdf_info(p)
            print(f"{p}: {i['width_cm']:.2f} x {i['height_cm']:.2f} cm ({i['width_in']:.3f} x {i['height_in']:.3f} in); "
                  f"fonts {i['fonts']}; embedded={i['embedded']}; type3={i['type3_fonts']}")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
