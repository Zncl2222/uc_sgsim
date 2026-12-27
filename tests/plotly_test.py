import sys

import numpy as np
import pytest

from uc_sgsim import Gaussian, UCSgsim


@pytest.fixture
def simulation():
    return UCSgsim(3, 2, Gaussian(35, 1, 17.32, 1))


@pytest.mark.parametrize('shape', [(2, 3), (2, 3, 1)])
def test_plotly_realizations(simulation, shape):
    pytest.importorskip('plotly')
    simulation.random_fields = np.arange(6).reshape(shape)

    figure = simulation.plotly_plot()
    assert len(figure.data) == 2
    np.testing.assert_array_equal(figure.data[0].y, [0, 1, 2])
    np.testing.assert_array_equal(figure.data[1].y, [3, 4, 5])

    selected = simulation.plotly_plot([1], mean=1.5, y_title='Elevation')
    assert len(selected.data) == 1
    assert selected.data[0].name == 'Realization 1'
    np.testing.assert_array_equal(selected.data[0].y, [4.5, 5.5, 6.5])
    assert selected.layout.shapes[0].y0 == 1.5
    assert selected.layout.yaxis.title.text == 'Elevation'
    np.testing.assert_array_equal(simulation.random_fields, np.arange(6).reshape(shape))


def test_plotly_missing_dependency(simulation, monkeypatch):
    simulation.random_fields = np.zeros((2, 3))
    monkeypatch.setitem(sys.modules, 'plotly', None)
    monkeypatch.setitem(sys.modules, 'plotly.graph_objects', None)
    with pytest.raises(ImportError, match='pip install plotly'):
        simulation.plotly_plot()


def test_plotly_rejects_multidimensional_grid(simulation):
    pytest.importorskip('plotly')
    simulation.random_fields = np.zeros((2, 3, 4))
    with pytest.raises(ValueError, match='one-dimensional'):
        simulation.plotly_plot()
