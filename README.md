# complexity-parasites

Companion repository of the paper

> **[title]**, [authors], [journal] ([year]). DOI: [to be added on publication]

It holds the code that makes every model figure of the paper (Figures 2 to 5), the data the slower figures are drawn
from, and a notebook that makes all of them in one place and lets you change the parameters and run the simulations
again.

The model: hosts that become more complex by mutation at birth pay a replication cost and gain shielding against
parasites. There are two versions: the two-class model (simple and complex hosts, Figures 2 and 3), and the complexity
ladder (host classes c = 0..C, Figures 4 and 5). Each script's docstring gives the equations and describes the panels.

## Contents

| folder | figure | script |
|---|---|---|
| `FIG2_regimes/` | Fig. 2: two-class model, steady state against the parasite reproductive number R0 | `notes_r0.py` |
| `FIG3_minimal_heatmap/` | Fig. 3: complex fraction against shielding a/r and R0 | `notes_adep.py` |
| `FIG4_distribution/` | Fig. 4: regimes and oscillations of the complexity ladder (C = 2) | `fig4_ladder_v2_C2.py` |
| `FIG5_bending/` | Fig. 5: stationary class distribution under curved cost and shielding schedules (C = 24) | `FIG5_bending.py` |

- Each folder holds one self-contained script (all model code included) and its output, as PDF and PNG.
- `data/` (in FIG4 and FIG5) holds the cached simulation results.
- `parasites_complexity.ipynb` is the notebook.
- `pubfig.py` is the shared plotting style.

Some figures in the paper had their labels touched up by hand; those versions sit next to the generated ones (e.g.
`FIG3_minimal_heatmap.pdf`, `FIG4_distribution.pdf`).

## Environment

You need [uv](https://docs.astral.sh/uv/) and Python 3.12 or later; uv installs Python too if needed. After cloning,
run this from the repository root:

    uv sync

It creates `.venv/` with the exact versions in `uv.lock`: numpy, scipy, matplotlib, cmcrameri, ipykernel and
ipywidgets.

## Reproducing the figures

**Scripts.** Each script writes its PDF and PNG next to itself:

    uv run FIG2_regimes/notes_r0.py
    uv run FIG3_minimal_heatmap/notes_adep.py
    uv run FIG4_distribution/fig4_ladder_v2_C2.py
    uv run FIG5_bending/FIG5_bending.py

- FIG2 and FIG3 compute in seconds.
- FIG4 and FIG5 redraw from the data in their `data/` folder. Add `--recompute` to rerun the simulations, which takes a
  few minutes each on a laptop, in parallel on all cores.
- Every parameter is a command-line option; `--help` lists them.
- FIG3 and FIG4 also take `--cmap lajolla`, an alternative colour map.

**Notebook.** It makes all four figures with the same code. For each figure it has a panel of sliders to change the
parameters and run the model again:

    uv run --with jupyterlab jupyter lab parasites_complexity.ipynb

You can also open it in VS Code with the `.venv` kernel. Then **Run All**, which takes about ten seconds.

- In code, `fig4.make(b=0.5)` (and so on) takes any parameter; `fig4.DEFAULTS` lists them, with the paper values.
- Results away from the paper values are cached in `notebook_out/`.
- The figures saved from the panels also go to `notebook_out/`.

## Citation

If you use this code, please cite the paper above (the reference will be completed on publication).
