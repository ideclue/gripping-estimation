"""Shared report style for the GNN figures.

The constants and rcParams are copied unchanged from the group notebooks on main
(01_data_preprocessing, 02_cnn_force_regression, 04_evaluation_and_report), so GNN
figures match the data, CNN and evaluation figures. If the group style changes there,
change it here too.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

REPORT_SPLITS = {'train': '#17645d', 'val': '#a45c0c', 'test': '#43569a'}
REPORT_MODELS = {'cnn': '#17645d', 'gnn': '#43569a'}
REPORT_MUTED = '#475569'
REPORT_INK = '#172b35'
REPORT_GRID = '#dbe4e7'

# Per-axis colours and line styles, as in the CNN training curves.
AXIS_STYLES = {'fx': ('#17645d', '-'), 'fy': ('#a45c0c', '--'), 'fz': ('#43569a', ':')}
AXES = ('fx', 'fy', 'fz')
SPLIT_NAMES = {'train': 'Train', 'val': 'Validation', 'test': 'Test'}
# Display names for the GNN layer types.
CONV_LABELS = {'gat': 'GATv2', 'gcn': 'GCN', 'edgeconv': 'EdgeConv', 'mlp': 'MLP (no message passing)'}
# Force unit used in axis labels, matching the group notebooks.
FORCE_UNIT = 'N'
# Attribution colour maps: magnitudes use the CNN Grad-CAM map, signed values a diverging map.
MAGNITUDE_CMAP = 'inferno'
SIGNED_CMAP = 'RdBu_r'

STYLE = {
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'text.color': REPORT_INK, 'axes.labelcolor': REPORT_INK,
    'axes.edgecolor': '#9aabb2', 'axes.linewidth': .8,
    'xtick.color': REPORT_MUTED, 'ytick.color': REPORT_MUTED,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.titlesize': 11, 'axes.titlelocation': 'left',
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.fontsize': 8,
    'grid.color': REPORT_GRID, 'grid.linewidth': .7,
    'savefig.facecolor': 'white',
}
plt.rcParams.update(STYLE)


def force_label(text: str) -> str:
    """'Measured force' -> 'Measured force (N)'."""
    return f'{text} ({FORCE_UNIT})'


def header(fig, x: float, y: float, title: str, subtitle: str | None = None, gap: float = .05) -> None:
    """Figure title and grey subtitle, placed like the group notebooks do."""
    fig.text(x, y, title, fontsize=17, fontweight='bold')
    if subtitle:
        fig.text(x, y - gap, subtitle, fontsize=10, color=REPORT_MUTED)


def panel_title(panel, text: str, fontsize: float = 11) -> None:
    panel.set_title(text, loc='left', fontweight='bold', fontsize=fontsize)


def tidy(panel, grid: bool = True) -> None:
    """Light y-grid, no top/right spines, small ticks."""
    if grid:
        panel.grid(axis='y', alpha=.75)
    panel.spines[['top', 'right']].set_visible(False)
    panel.tick_params(labelsize=8)


def image_panel(panel) -> None:
    panel.set_xticks([])
    panel.set_yticks([])
    for side in ('top', 'right', 'bottom', 'left'):
        panel.spines[side].set_visible(False)


def export(fig, path: Path, pdf: bool = True) -> None:
    """Save as PNG (and PDF) at 300 dpi, like the group notebooks, then close the figure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.pdf') if pdf else ('.png',):
        fig.savefig(path.with_suffix(suffix), dpi=300)
    plt.close(fig)
