import matplotlib
import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

from nlplay.utils.plotting import plot_axes


@pytest.fixture
def pyplot_agg():
    """pyplot on the non interactive Agg backend for this test only."""
    backend = matplotlib.get_backend()
    plt.switch_backend("Agg")
    yield plt
    plt.close("all")
    plt.switch_backend(backend)


def test_new_figures_do_not_use_pyplot(tmp_path):
    before = plt.get_fignums()
    with plot_axes(output_path=str(tmp_path / "plot.png")) as ax:
        ax.plot([0, 1], [0, 1])
    assert plt.get_fignums() == before
    assert (tmp_path / "plot.png").read_bytes()[:4] == b"\x89PNG"


@pytest.mark.parametrize("name,header", [("plot.pdf", b"%PDF"), ("plot.svg", b"<?xml")])
def test_format_follows_the_extension(tmp_path, name, header):
    with plot_axes(output_path=str(tmp_path / name)) as ax:
        ax.plot([0, 1], [0, 1])
    assert (tmp_path / name).read_bytes().startswith(header)


def test_several_axes(tmp_path):
    with plot_axes(nrows=2, output_path=str(tmp_path / "plot.png")) as axes:
        assert len(axes) == 2
        axes[1].plot([0, 1], [0, 1])
    assert (tmp_path / "plot.png").stat().st_size > 0


def test_axes_of_a_subfigure_save_the_root_figure(tmp_path):
    ax = Figure().subfigures(1, 2)[1].subplots()
    with plot_axes(ax=ax, output_path=str(tmp_path / "plot.png")):
        ax.plot([0, 1], [0, 1])
    assert (tmp_path / "plot.png").read_bytes()[:4] == b"\x89PNG"


def test_shown_figures_are_closed(pyplot_agg, monkeypatch):
    shown = []
    monkeypatch.setattr(pyplot_agg, "show", lambda: shown.append(pyplot_agg.get_fignums()))
    with plot_axes(show=True) as ax:
        ax.plot([0, 1], [0, 1])
    assert len(shown) == 1 and len(shown[0]) == 1
    assert pyplot_agg.get_fignums() == []

    with pytest.raises(RuntimeError):
        with plot_axes(show=True):
            raise RuntimeError("drawing failed")
    assert pyplot_agg.get_fignums() == []
