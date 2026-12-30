"""Optional interactive figures for one-dimensional SGSIM results."""

import numpy as np
import plotly.graph_objects as go
from scipy.stats import norm

from uc_sgsim.sgsim import UCSgsim


class PlotlyPlot:
    """Wrap a simulation without changing its Matplotlib plotting methods."""

    def __init__(self, simulation: UCSgsim):
        self.simulation = simulation

    @property
    def _fields(self) -> np.ndarray:
        """Return one row per realization for both Python and C engines."""
        fields = getattr(self.simulation, 'random_fields', None)
        if fields is None:
            raise ValueError('Run the simulation before plotting random fields.')
        if fields.ndim == 3 and fields.shape[-1] == 1:
            return fields[:, :, 0]
        if fields.ndim != 2:
            raise ValueError('Interactive plots require a one-dimensional grid.')
        return fields

    def _figure(self, title, ylabel, xlabel='Distance'):
        fig = go.Figure()
        fig.update_layout(
            title=f'{title} ({self.simulation.vmodel_name})',
            xaxis_title=xlabel,
            yaxis_title=ylabel,
            template='plotly_white',
        )
        return fig

    def mean_plot(self, mean=0) -> go.Figure:
        """Compare the sample mean at each location with the target mean."""
        fig = self._figure('Mean', 'Mean')
        fig.add_scatter(y=self._fields.mean(axis=0) + mean, mode='lines+markers')
        fig.add_hline(y=mean, line_dash='dash')
        return fig

    def variance_plot(self) -> go.Figure:
        """Compare the population variance at each location with the sill."""
        fig = self._figure('Variance', 'Variance')
        fig.add_scatter(y=self._fields.var(axis=0), mode='lines+markers')
        fig.add_hline(y=self.simulation.vsill, line_dash='dash')
        return fig

    @staticmethod
    def _normal_fit(fig, values, cumulative=False):
        sigma = values.std()
        if sigma == 0:
            return
        x = np.linspace(values.min(), values.max(), 200)
        fit = norm(loc=values.mean(), scale=sigma)
        fig.add_scatter(
            x=x,
            y=fit.cdf(x) if cumulative else fit.pdf(x),
            mode='lines',
            line_dash='dash',
            name='Normal fit',
        )

    def hist_plot(self, x_location: int) -> go.Figure:
        """Plot a density histogram at one grid location."""
        values = self._fields[:, x_location]
        fig = self._figure(f'Histogram at x = {x_location}', 'Density', 'Value')
        fig.add_histogram(x=values, histnorm='probability density', name='Empirical')
        self._normal_fit(fig, values)
        return fig

    def cdf_plot(self, x_location: int) -> go.Figure:
        """Show the empirical CDF with one jump per distinct value."""
        values = self._fields[:, x_location]
        x, counts = np.unique(values, return_counts=True)
        fig = self._figure(f'CDF at x = {x_location}', 'Probability', 'Value')
        fig.add_scatter(
            x=np.r_[x[0], x],
            y=np.r_[0, counts.cumsum() / len(values)],
            mode='lines',
            line_shape='hv',
            name='Empirical',
        )
        self._normal_fit(fig, values, cumulative=True)
        return fig

    def theory_variogram_plot(self) -> go.Figure:
        """Plot the covariance model's theoretical variogram."""
        sim = self.simulation
        fig = self._figure('Variogram', 'Semivariance', 'Lag (m)')
        fig.add_scatter(
            x=sim.vbandwidth,
            y=sim.vmodel.var_compute(sim.vbandwidth),
            mode='markers',
            name='Theoretical',
        )
        return fig

    def variogram_plot(self) -> go.Figure:
        """Compare individual and mean variograms with the theoretical model."""
        sim = self.simulation
        sim._variogram_validate()
        fig = self.theory_variogram_plot()
        for index, row in enumerate(sim.variogram):
            fig.add_scatter(
                x=sim.vbandwidth,
                y=row,
                mode='lines',
                opacity=0.25,
                name=f'Realization {index}',
            )
        fig.add_scatter(
            x=sim.vbandwidth,
            y=sim.variogram.mean(axis=0),
            mode='lines',
            name='Mean',
        )
        return fig
