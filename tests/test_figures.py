"""The figures that the files at hand allow."""
from matplotlib import pyplot as plt

from analysis import figures


def missing(results):
    raise FileNotFoundError(2, "No such file or directory", "data/outlines.npz")


def test_a_figure_without_its_data_does_not_stop_the_others(tmp_path, monkeypatch, capsys):
    for n in range(1, 7):
        monkeypatch.setattr(figures, f"figure{n}", missing if n in (1, 2) else lambda results: plt.figure())
    figures.write({}, tmp_path)
    assert sorted(p.name for p in tmp_path.glob("*.png")) == ["figure3.png", "figure4.png", "figure5.png", "figure6.png"]
    assert capsys.readouterr().out.count("data/outlines.npz") == 2
