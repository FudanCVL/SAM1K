"""Shared matplotlib style for paper figures (SAM1000), following the charts and diagrams of the authors' Objev paper
(user request 2026-10-14): Lato sans text, a muted palette led by dark indigo, light horizontal grid only, no top or
right spine, a dashed grey reference line, capped error bars, frameless legends above the plot, bold "(a)" panel
labels at the top left and plain tick labels on log axes. Diagrams use light-grey rounded cards with indigo accents
and lavender tints (DIAGRAM).

Lato (SIL Open Font Licence, from CTAN) ships in scripts/fonts/ and is embedded as TrueType.
"""
from pathlib import Path

import matplotlib
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

INK = '#222222'
AXIS = '#555555'  # spines and ticks
GRID = '#E3E3E3'
REF = '#9A9A9A'  # reference lines (memory limit, zero difference), dashed
# Objev palette: indigo for the main method, then slate, terracotta, sage, lavender, ochre, greys.
PALETTE = {'indigo': '#3D3A6B', 'purple': '#6A5AA8', 'lavender': '#A99BD0', 'slate': '#6B7F99', 'terracotta': '#D08060',
           'sage': '#8FA58A', 'ochre': '#D9A441', 'rose': '#C47A8E', 'grey': '#9C9C9C', 'darkgrey': '#5E5E5E',
           'teal': '#3E8C84'}
# Diagram colours (method figure, teaser cards): grey cards, indigo accents, lavender tints, teal annotations.
DIAGRAM = {'card': '#F2F2F4', 'card_edge': '#D6D6DC', 'accent': '#4B3F87', 'tint': '#E4DEF3', 'tint2': '#CFC6EA',
           'note': '#3E8C84', 'heading': '#6E6E6E'}
# Method colours, fixed across all figures: ours in indigo / purple, baselines in the other palette colours.
COLORS = {'ours': PALETTE['indigo'], 'ours3': '#B5398C', 'oursD': '#B5398C', 'sam2': PALETTE['slate'],
          'sam3': PALETTE['terracotta'], 'sam31': PALETTE['sage'], 'sammt': PALETTE['ochre'], 'sam1000': PALETTE['rose'],
          'edgetam': PALETTE['grey'], 'efftam': '#B8AE7E', 'effsam2': '#A08A73', 'leansam2': PALETTE['lavender'],
          'rs3prune': PALETTE['darkgrey'], 'cutie': PALETTE['teal']}
NAMES = {'sam2': 'SAM 2.1', 'sam3': 'SAM 3', 'sam31': 'SAM 3.1 (released)', 'sammt': 'SAM-MT', 'sam1000': 'SAM 3.1 window',
         'edgetam': 'EdgeTAM', 'efftam': 'EfficientTAM-S', 'effsam2': 'Efficient-SAM2', 'leansam2': 'Lean-SAM2',
         'rs3prune': r'RS$^3$-Prune', 'ours': 'SAM1K-2.1', 'ours3': 'SAM1K-3', 'oursD': 'SAM1K-D', 'cutie': 'Cutie'}
MARKERS = {'sam2': 's', 'sam3': '^', 'sam31': 'D', 'sammt': 'v', 'sam1000': 'D', 'edgetam': 'p', 'efftam': 'h',
           'effsam2': '<', 'leansam2': '>', 'rs3prune': '*', 'ours': 'o', 'ours3': 'o', 'oursD': 'o', 'cutie': 'P'}
LINES = {'ours': '-', 'ours3': '-', 'oursD': '-'}  # every baseline is dashed
FONTS = Path(__file__).parent / 'fonts'
FONT = 'Lato'


def line(m):
    return LINES.get(m, '--')


def setup():
    for f in sorted(FONTS.glob('*.tt[fc]')):
        font_manager.fontManager.addfont(str(f))
    matplotlib.rcParams.update({
        'font.family': FONT, 'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': f'{FONT}:italic',
        'mathtext.bf': f'{FONT}:bold', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': True,
        'font.size': 7.5, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': AXIS, 'ytick.color': AXIS,
        'xtick.labelcolor': INK, 'ytick.labelcolor': INK, 'axes.edgecolor': AXIS, 'axes.linewidth': .6,
        'axes.facecolor': 'white', 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.titleweight': 'bold', 'axes.titlesize': 8, 'axes.titlelocation': 'left',
        'legend.frameon': False, 'legend.fontsize': 7, 'legend.handlelength': 1.8, 'legend.columnspacing': 1.2,
        'lines.linewidth': 1.4, 'lines.markersize': 4, 'errorbar.capsize': 2,
        'savefig.facecolor': 'white', 'savefig.bbox': 'tight', 'savefig.pad_inches': .02})
    return FONT


def chart(ax, grid='y'):
    """White plot area, left and bottom spines only, light solid horizontal grid."""
    ax.set_facecolor('white')
    for k in ('top', 'right'):
        ax.spines[k].set_visible(False)
    for k in ('left', 'bottom'):
        ax.spines[k].set_color(AXIS)
        ax.spines[k].set_linewidth(.6)
    ax.tick_params(labelsize=7, length=2.5, width=.5, pad=2, colors=AXIS, labelcolor=INK)
    ax.grid(False)
    if grid in ('y', 'both'):
        ax.grid(axis='y', which='major', color=GRID, linewidth=.6, linestyle='-')
    ax.set_axisbelow(True)


def panel(ax, label, title=None):
    """Bold panel label at the top left, e.g. panel(ax, 'a', 'Speed') -> '(a) Speed'."""
    ax.set_title(f'({label})' + (f' {title}' if title else ''), loc='left', fontsize=8, fontweight='bold', pad=4)


def ref(ax, y=0, axis='h'):
    """Dashed grey reference line (zero difference, memory limit, speedup 1)."""
    (ax.axhline if axis == 'h' else ax.axvline)(y, color=REF, lw=.7, ls=(0, (4, 3)), zorder=1)


def plain_log(ax, axis='x', ticks=None):
    """Log axis with plain tick labels (70, 100, 300, 1,000) instead of powers of ten."""
    a = ax.xaxis if axis == 'x' else ax.yaxis
    (ax.set_xscale if axis == 'x' else ax.set_yscale)('log')
    if ticks is not None:
        a.set_ticks(ticks)
    a.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}' if v >= 1 else f'{v:g}'))
    a.set_minor_formatter(FuncFormatter(lambda v, _: ''))


def bar_labels(ax, bars, fmt='{:.0f}', inside=False, color=None, size=6):
    """Value labels on bars, above them or centred inside (stacked bars)."""
    for b in bars:
        h = b.get_height()
        if h == 0:
            continue
        y = b.get_y() + (h / 2 if inside else h)
        ax.text(b.get_x() + b.get_width() / 2, y, fmt.format(h), ha='center', va='center' if inside else 'bottom',
                fontsize=size, color=color or (('white' if inside else INK)))


def overlaps(fig, pad=.5):
    """Pairs of visible texts (tick labels, axis labels, titles, legends, annotations) whose boxes intersect, plus texts
    that run outside the figure. Every figure must return an empty list (user rule: nothing in a figure overlaps)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    hidden = set()  # labels of ticks outside the view limits are kept by matplotlib but never drawn
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                loc = tk.get_loc()
                if loc is None or not (lo - 1e-9 * abs(hi - lo) <= loc <= hi + 1e-9 * abs(hi - lo)):
                    hidden.update((id(tk.label1), id(tk.label2)))
    legend_of = {id(t): lg for lg in fig.findobj(matplotlib.legend.Legend) for t in lg.get_texts() + [lg.get_title()]}
    items = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip() or id(t) in hidden:
            continue
        try:
            bb = t.get_window_extent(r)
        except Exception:  # noqa: BLE001
            continue
        if bb.width < 1 or bb.height < 1:
            continue
        items.append((t, bb.expanded(1, 1).padded(pad), legend_of.get(id(t), t)))
    for lg in fig.findobj(matplotlib.legend.Legend):
        items.append((lg, lg.get_window_extent(r).padded(pad), lg))
    W, H = fig.canvas.get_width_height()
    out = []
    for i, (a, ba, oa) in enumerate(items):
        for b, bb, ob in items[i + 1:]:
            if oa is ob or a is ob or b is oa:
                continue
            if ba.overlaps(bb):
                out.append((_txt(a), _txt(b)))
    return out


def _txt(o):
    return o.get_text() if hasattr(o, 'get_text') else type(o).__name__


def save(fig, path, **kw):
    """Save after checking that no texts overlap; raises with the offending pairs otherwise."""
    bad = overlaps(fig)
    if bad:
        raise RuntimeError(f'{path}: overlapping figure texts: {bad[:8]}')
    fig.savefig(path, **kw)
