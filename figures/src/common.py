"""Shared style for the paper figures (rev2 B4).

Every data figure is drawn at its final printed size and saved without cropping:
- 13.5 cm wide (MDPI text width), or 6.5 cm for a half-width panel;
- fonts of at least 8 pt at that size, sans-serif (Arial, else Helvetica, else DejaVu Sans);
- one colour and one marker per controller, the same in every figure, from Paul Tol's
  colour-blind-safe "muted" scheme (grey for the DA-ONLY reference);
- legends outside the data area;
- vector PDF with embedded TrueType fonts (pdf.fonttype 42) plus a 600 dpi PNG.

Run any figure script from the repository root, e.g.

    .venv/bin/python figures/src/fig_scores_T1.py

The active protocol ($PVBESS_PROTOCOL, default configs/journal.yaml) selects the
results directory (results/<subdir>/) and the output directory (figures/<subdir>/).
$PVBESS_FIGURES_OUT, if set, overrides the output directory (used for previews).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pv_bess_gym.benchmark.tasks import figures_root, results_root  # noqa: E402

RESULTS = results_root()
FIGURES = Path(os.environ["PVBESS_FIGURES_OUT"]) if os.environ.get("PVBESS_FIGURES_OUT") else figures_root()
CM = 1 / 2.54
FULL_CM, HALF_CM = 13.5, 6.5
WIDTH_IN = FULL_CM * CM                  # kept for scripts that still read it
MIN_PT = 8.0
NOTE_PT = 8.0
TASKS = ["T1-Nominal", "T2-Forecast", "T3-Gate", "T4-Ageing", "T5-Combined"]
ORDER = ["da-only", "da-opt-rbc", "da-opt-rt-mpc", "da-opt-id-mpc", "da-opt-mpc", "da-opt-daid-mpc",
         "da-opt-daid-mpc-rt-mpc", "da-opt-ppo", "da-opt-sac", "da-opt-ppol", "da-opt-daid-resppo"]
LABELS = {"da-only": "DA-ONLY", "da-opt-rbc": "DA-OPT-RBC", "da-opt-rt-mpc": "DA-OPT-RT-MPC",
          "da-opt-id-mpc": "DA-OPT-ID-MPC", "da-opt-mpc": "DA-OPT-MPC", "da-opt-daid-mpc": "DA-OPT-DAID-MPC",
          "da-opt-daid-mpc-rt-mpc": "DA-OPT-DAID-MPC/RT-MPC", "da-opt-ppo": "DA-OPT-PPO",
          "da-opt-sac": "DA-OPT-SAC", "da-opt-ppol": "DA-OPT-PPOL",
          "da-opt-daid-resppo": "DA-OPT-DAID-RESPPO"}
# Paul Tol, "muted" qualitative scheme (colour-blind safe, 9 hues) + grey for the reference.
COLORS = {"da-only": "#777777", "da-opt-rbc": "#88CCEE", "da-opt-rt-mpc": "#CC6677", "da-opt-id-mpc": "#DDCC77",
          "da-opt-mpc": "#117733", "da-opt-daid-mpc": "#332288", "da-opt-daid-mpc-rt-mpc": "#44AA99",
          "da-opt-ppo": "#999933", "da-opt-sac": "#882255", "da-opt-ppol": "#AA4499",
          "da-opt-daid-resppo": "#1a1a19"}   # rev2 R4: ink (the nine muted hues are in use)
MARKERS = {"da-only": "x", "da-opt-rbc": "o", "da-opt-rt-mpc": "s", "da-opt-id-mpc": "^", "da-opt-mpc": "D",
           "da-opt-daid-mpc": "h", "da-opt-daid-mpc-rt-mpc": "p", "da-opt-ppo": "v", "da-opt-sac": "P",
           "da-opt-ppol": "*", "da-opt-daid-resppo": "X"}
# Settlement components (decomposition figure): same scheme, a separate role.
COMPONENT_COLORS = {"DAM": "#332288", "Intraday": "#88CCEE", "aFRR capacity": "#DDCC77", "aFRR activation": "#999933",
                    "Imbalance": "#44AA99", "Degradation": "#AA4499", "Penalties": "#CC6677",
                    "Terminal value": "#882255"}
INK, MUTED, GRID = "#1a1a19", "#4d4c47", "#dcdad2"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": MIN_PT, "axes.titlesize": MIN_PT, "axes.labelsize": MIN_PT,
    "xtick.labelsize": MIN_PT, "ytick.labelsize": MIN_PT, "legend.fontsize": MIN_PT,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.sf": "Arial",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "figure.constrained_layout.use": True,
})


def figure(width: str = "full", height_cm: float = 7.0, **kwargs):
    """A figure at its final printed size: width 'full' (13.5 cm) or 'half' (6.5 cm)."""
    w = FULL_CM if width == "full" else HALF_CM
    return plt.subplots(figsize=(w * CM, height_cm * CM), **kwargs)


def note(fig, text: str) -> None:
    """A note under the plot, inside the figure (constrained layout keeps room for it)."""
    fig.supxlabel(text, fontsize=NOTE_PT, color=MUTED, x=0.0, ha="left", wrap=True)


def style(ax, grid_axis: str = "x") -> None:
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK)
    getattr(ax, f"{grid_axis}axis").grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def summary(task: str) -> dict:
    return json.loads((RESULTS / f"summary_{task}.json").read_text())


def save(fig, name: str) -> None:
    """PDF (embedded fonts) and 600 dpi PNG at exactly the figure size (no tight crop)."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=600)
    w, h = fig.get_size_inches()
    small = [t for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_fontsize() < MIN_PT - 1e-9]
    if small:
        raise RuntimeError(f"{name}: {len(small)} text items below {MIN_PT} pt, e.g. {small[0].get_text()!r}")
    print(f"-> {FIGURES / name}.pdf  ({w / CM:.1f} x {h / CM:.1f} cm, fonts >= {MIN_PT:g} pt)")
