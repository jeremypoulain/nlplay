from contextlib import contextmanager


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
    plt = fig = None
    if ax is None:
        if show:
            import matplotlib.pyplot as plt

            fig = plt.figure()
        else:
            from matplotlib.figure import Figure

            fig = Figure()
        ax = fig.subplots(**subplots_kw)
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


def _root_figure(artist):
    """The top-level figure of artist, a SubFigure's parent included (get_figure(root=True) needs Matplotlib 3.10)."""
    try:
        return artist.get_figure(root=True)
    except TypeError:
        figure = artist.figure
        # Before 3.10, a SubFigure's figure attribute is its root figure, and a Figure's is itself
        return figure.figure
