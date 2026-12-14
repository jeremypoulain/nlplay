from contextlib import ExitStack, contextmanager

import matplotlib
from matplotlib import cycler
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

# Categorical series colors, in a fixed order whose first three stay distinct for color-blind readers in every
# pairing (nlplay plots draw at most three series), then chart inks: text, secondary text (axes, ticks, legend,
# reference lines), hairline grid and axis baseline.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
SURFACE = "#ffffff"

# Applied to the figures nlplay creates, never to axes or figures passed in by the caller
STYLE = {
    "axes.prop_cycle": cycler(color=SERIES_COLORS),
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASELINE,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "axes.titlelocation": "left",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlepad": 12,
    "axes.titlecolor": INK,
    "axes.labelsize": 10,
    "axes.labelcolor": INK_SECONDARY,
    "text.color": INK,
    "font.size": 10,
    "xtick.color": BASELINE,
    "ytick.color": BASELINE,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.size": 3,
    "ytick.major.size": 0,
    "xtick.minor.size": 2,
    "ytick.minor.size": 0,
    "lines.linewidth": 1.8,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "legend.frameon": False,
    "legend.fontsize": 9,
    "legend.labelcolor": INK,
    "figure.constrained_layout.use": True,
}


def reference_line(ax, x=None, y=None, **kwargs):
    """A dashed reference line (threshold, suggestion, ideal), in the secondary ink, never a series color."""
    style = dict(color=INK_SECONDARY, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1.5) | kwargs
    return ax.axvline(x, **style) if x is not None else ax.axhline(y, **style)


def percent_axis(axis):
    """Ticks of a share axis (values in [0, 1]) shown as percentages."""
    axis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))


@contextmanager
def plot_axes(ax=None, show=False, output_path=None, dpi=150, **subplots_kw):
    """
    Axes to draw a plot on, the figure being saved, shown or closed on exit.
    :param ax: axes to draw on, a new figure is created if None.
    :param show: show the new figure with pyplot, this waits for its window to be closed outside of notebooks.
        Otherwise the new figure does not use pyplot, hence no GUI backend nor global state.
    :param output_path: optional file path, its extension gives the format (png, pdf, svg...). The whole figure
        of ax is saved.
    :param dpi: resolution of the saved raster images.
    :param subplots_kw: Figure.subplots arguments of the new figure, e.g. nrows=2.
    :yields: ax, or the axes of the new figure (an array of axes when several).
    """
    with ExitStack() as stack:
        plt = fig = None
        if ax is None:
            stack.enter_context(matplotlib.rc_context(STYLE))
            ax, plt, fig = _new_axes(show, subplots_kw)
        try:
            yield ax
            if output_path is not None:
                first = ax.flat[0] if hasattr(ax, "flat") else ax
                _root_figure(first).savefig(output_path, dpi=dpi, bbox_inches="tight")
            if plt is not None:
                plt.show()
        finally:
            if plt is not None:
                plt.close(fig)


def _new_axes(show, subplots_kw):
    # pyplot is only imported to show a figure: otherwise no GUI backend and no global state
    if show:
        import matplotlib.pyplot as plt

        fig = plt.figure()
    else:
        plt, fig = None, Figure()
    return fig.subplots(**subplots_kw), plt, fig


def _root_figure(artist):
    """The top-level figure of artist, a SubFigure's parent included (get_figure(root=True) needs Matplotlib 3.10)."""
    try:
        return artist.get_figure(root=True)
    except TypeError:
        figure = artist.figure
        # Before 3.10, a SubFigure's figure attribute is its root figure, and a Figure's is itself
        return figure.figure
