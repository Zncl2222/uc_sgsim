import numpy as np
import pytest

from uc_sgsim import Gaussian, UCSgsim
from uc_sgsim.exception import VariogramDoesNotCompute

pytest.importorskip('plotly')
from uc_sgsim.plotting.interactive import PlotlyPlot  # noqa: E402


@pytest.fixture
def sim():
    return UCSgsim(4, 3, Gaussian(3, 1, 2, 1))


@pytest.mark.parametrize('python_engine', [True, False])
def test_moments(sim, python_engine):
    fields = np.arange(12).reshape(3, 4)
    sim.random_fields = fields[:, :, None] if python_engine else fields
    plots = PlotlyPlot(sim)
    np.testing.assert_array_equal(plots.mean_plot(5).data[0].y, [9, 10, 11, 12])
    np.testing.assert_allclose(plots.variance_plot().data[0].y, fields.var(axis=0))
    assert plots.variance_plot().layout.shapes[0].y0 == sim.vsill


def test_distributions(sim):
    sim.random_fields = np.array([[1, 4, 0, 1], [1, 2, 0, 1], [1, 4, 0, 1]])
    plots = PlotlyPlot(sim)
    hist = plots.hist_plot(1)
    np.testing.assert_array_equal(hist.data[0].x, [4, 2, 4])
    assert hist.data[0].histnorm == 'probability density'
    assert len(hist.data) == 2
    cdf = plots.cdf_plot(1)
    np.testing.assert_array_equal(cdf.data[0].x, [2, 2, 4])
    np.testing.assert_allclose(cdf.data[0].y, [0, 1 / 3, 1])
    assert len(plots.cdf_plot(0).data) == len(plots.hist_plot(0).data) == 1


def test_variogram(sim):
    plots = PlotlyPlot(sim)
    with pytest.raises(VariogramDoesNotCompute):
        plots.variogram_plot()
    sim.variogram = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]])
    fig = plots.variogram_plot()
    assert len(fig.data) == 5
    np.testing.assert_array_equal(fig.data[0].x, sim.vbandwidth)
    np.testing.assert_allclose(fig.data[0].y, sim.vmodel.var_compute(sim.vbandwidth))
    np.testing.assert_array_equal(fig.data[-1].y, [0, 2, 3])


def test_invalid_fields(sim):
    plots = PlotlyPlot(sim)
    with pytest.raises(ValueError, match='Run'):
        plots.mean_plot()
    sim.random_fields = np.zeros((3, 4, 2))
    with pytest.raises(ValueError, match='one-dimensional'):
        plots.mean_plot()
