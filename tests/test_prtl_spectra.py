'''Spectra binned from the particle files: the binning itself, and the spectra
panel run end to end on the sample data with a stand-in for MainApp.'''
import argparse
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.gridspec as gridspec
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import data_loading
import phase_space
import plot_axes
import prtl_spectra
from spectra import SpectralPanel

DATA = pathlib.Path(__file__).resolve().parent / 'data'
RUNS = {'v1': {'Param': DATA / 'tristan_v1' / 'param.041',
               'Prtl': DATA / 'tristan_v1' / 'prtl.tot.041',
               'Spect': DATA / 'tristan_v1' / 'spect.041'},
        'v2': {'Param': DATA / 'tristan_v2' / 'standard_structure' / 'params.00070',
               'Prtl': DATA / 'tristan_v2' / 'standard_structure' / 'prtl' / 'prtl.tot.00070',
               'Spect': DATA / 'tristan_v2' / 'standard_structure' / 'spec' / 'spec.tot.00070'}}
CLI_ARGS = argparse.Namespace(electron_spectra=None, ion_spectra=None)
PRTL_KEYS = {'ui', 'vi', 'wi', 'ue', 've', 'we', 'xi', 'yi', 'zi', 'xe', 'ye', 'ze'}


####
#
# Binning
#
####

class FakeQuantities:
    '''Just enough of phase_space.ParticleQuantities.'''
    def __init__(self, ux, uy, uz, boost=None):
        self.boost = boost
        self.u = phase_space.four_velocity(ux, uy, uz, boost)

    def __call__(self, quantity):
        ux, uy, uz, gamma = self.u
        return {'ux': ux, 'uy': uy, 'uz': uz, 'gamma': gamma,
                'betax': ux / gamma, 'betay': uy / gamma, 'betaz': uz / gamma}[quantity]


def test_spectrum_quantity_falls_back_to_spectral_type():
    params = {'spectral_type': 1, 'spect_quantity': None}
    assert prtl_spectra.spectrum_quantity(params.get) == 'energy'
    params['spect_quantity'] = 'uy'
    assert prtl_spectra.spectrum_quantity(params.get) == 'uy'
    # The saved spectra only hold momentum and energy
    assert prtl_spectra.spectrum_quantity(params.get, from_particles=False) == 'energy'


def test_energy_keeps_its_precision_for_slow_particles():
    u = np.array([1E-9, 1E-6, 1E-3, 1.0, 100.0])
    zero = np.zeros_like(u)
    energy = prtl_spectra.values_of(FakeQuantities(u, zero, zero), 'energy')
    # gamma - 1 would round to zero for the slowest
    assert energy[0] > 0
    np.testing.assert_allclose(energy[:3], u[:3]**2 / 2, rtol=1E-6)
    np.testing.assert_allclose(energy[-1], np.sqrt(1 + 100.0**2) - 1)


def test_beta_is_the_speed():
    q = FakeQuantities(np.array([3.0]), np.array([4.0]), np.array([0.0]))
    np.testing.assert_allclose(prtl_spectra.values_of(q, 'beta'), 5 / np.sqrt(26))


@pytest.mark.parametrize('log', [True, False])
def test_normalised_density_integrates_to_one(log):
    rng = np.random.default_rng(1)
    values = rng.lognormal(0, 1, 10000) if log else rng.normal(0, 1, 10000)
    edges = prtl_spectra.bin_edges([values], 50, log)
    dist, counted = prtl_spectra.density(values, edges, 1 / len(values))
    assert counted == len(values)
    np.testing.assert_allclose(np.sum(dist * np.diff(edges)), 1)


def test_species_share_bins():
    edges = prtl_spectra.bin_edges([np.array([1.0, 2.0]), np.array([0.01, 50.0])], 10, True)
    np.testing.assert_allclose([edges[0], edges[-1]], [0.01, 50.0])


def test_energy_spectrum_matches_a_maxwellian():
    '''p^4 f(p) of a sampled non-relativistic Maxwellian follows the analytic one.'''
    rng = np.random.default_rng(2)
    theta = 1E-3
    u = rng.normal(0, np.sqrt(theta), (3, 400000))
    energy = prtl_spectra.values_of(FakeQuantities(*u), 'energy')
    edges = prtl_spectra.bin_edges([energy], 60, True)
    gamma = prtl_spectra.bin_centres(edges, True)
    dnde, _ = prtl_spectra.density(energy, edges, 1 / len(energy))
    edist, momdist = prtl_spectra.energy_spectrum(dnde, gamma)
    p = np.sqrt((gamma + 1)**2 - 1)
    expected = p**4 * np.exp(-p**2 / (2 * theta)) / (2 * np.pi * theta)**1.5
    peak = (edist > 0.2 * edist.max())
    np.testing.assert_allclose(momdist[peak], expected[peak], rtol=0.05)


####
#
# The panel
#
####

class FakeTimeStep:
    value = 1


class FakeApp:
    def __init__(self, run, spectra=True, viewport=None):
        self.PathDict = {kind: [path] for kind, path in RUNS[run].items()}
        if not spectra:
            self.PathDict['Spect'] = [None]
        self.TimeStep = FakeTimeStep()
        self.MainParamDict = {'PrtlStride': 1, 'DoLorentzBoost': False, 'GammaBoost': 0.0,
                              'NumOfRows': 1, 'NumOfCols': 1, 'NumFontSize': 8, 'xLabelPad': 0,
                              'yLabelPad': 0, 'AxLabelSize': 8, 'legendLabelSize': 7}
        self.viewport = viewport
        self.shock_loc = 0.0
        self.dashes_options = [[], [3, 1]]
        self.ion_color, self.electron_color = 'C0', 'C1'
        self.ion_fit_color, self.electron_fit_color = 'C2', 'C3'
        self.DataDict = {}
        self.figure = Figure()
        self.gs0 = gridspec.GridSpec(1, 1)
        self.axes_extent = [4, 90, 0, 92]

    def PanelPositions(self):
        return [(0, 0)]

    def CellSpec(self, pos):
        return self.gs0[tuple(pos)]

    def is_viewport_zoomed(self):
        return self.viewport is not None

    def get_active_viewport(self):
        return self.viewport

    def load(self, keys):
        for key in keys:
            kind = 'Prtl' if key in PRTL_KEYS else 'Spect' if key in (
                'gamma', 'xsl', 'spece', 'specp', 'specerest', 'specprest') else 'Param'
            if key == 'gamma0':
                continue
            self.DataDict[key] = data_loading.load_dataset(self.PathDict[kind][0], key, cli_args=CLI_ARGS)


class FakeWrap:
    def __init__(self, app, **params):
        self.parent = app
        self.PlotTypeDict = {'SpectraPlot': SpectralPanel}
        self.chartType = 'SpectraPlot'
        self.figure = app.figure
        self.pos = (0, 0)
        self.params = dict(SpectralPanel.plot_param_dict)
        self.params.update(params)
        app.SubPlotList = [[self]]
        self.graph = SpectralPanel(app, self)

    def LoadKey(self, key):
        return self.parent.DataDict[key]

    def GetPlotParam(self, key):
        return self.params[key]

    def SetPlotParam(self, key, value, update_plot=True, NeedsRedraw=False):
        self.params[key] = value


def run_panel(app, data=None, **params):
    '''Draw a spectra panel, with any arrays in `data` standing in for those
    in the files.'''
    wrap = FakeWrap(app, **params)
    keys = wrap.graph.set_plot_keys()
    app.load(keys)
    app.DataDict.update(data or {})
    wrap.graph.LoadData()
    wrap.graph.draw()
    FigureCanvasAgg(app.figure).draw()
    return wrap.graph, keys


@pytest.mark.parametrize('run', ['v1', 'v2'])
@pytest.mark.parametrize('quantity', prtl_spectra.QUANTITIES)
def test_panel_bins_the_particles(run, quantity):
    graph, keys = run_panel(FakeApp(run), spect_source=1, spect_quantity=quantity)
    assert graph.from_particles()
    # Nothing is read from the spectra files
    assert not {'gamma', 'xsl', 'spece', 'specp'} & set(keys)
    (xi, ions), (xe, electrons) = graph.spectrum_data()
    assert len(xi) == len(ions) == len(xe) == len(electrons) == graph.GetPlotParam('prtl_bins')
    if quantity in prtl_spectra.FILE_QUANTITIES:
        # The fits rely on the species sharing bins
        np.testing.assert_array_equal(xi, xe)
    assert graph.prtl_counts == {0: 5, 1: 5}
    assert graph.axes.get_xscale() == ('log' if prtl_spectra.is_log(quantity) else 'linear')
    assert 'Binned 5 ions and 5 electrons' in graph.sampling_description()


@pytest.mark.parametrize('run', ['v1', 'v2'])
def test_panel_uses_the_particles_without_saved_spectra(run):
    graph, keys = run_panel(FakeApp(run, spectra=False), spect_source=0, spect_quantity='uz')
    assert graph.from_particles() and not graph.uses_int_region()
    assert graph.quantity() == 'uz'
    assert 'No spectra were saved' in graph.sampling_description()


@pytest.mark.parametrize('run', ['v1', 'v2'])
def test_panel_still_shows_the_saved_spectra(run):
    graph, keys = run_panel(FakeApp(run), spect_source=0, spect_quantity='uz', spectral_type=1)
    assert not graph.from_particles() and graph.uses_int_region()
    # 'uz' is not in the saved spectra, so it falls back to 'spectral_type'
    assert graph.quantity() == 'energy'
    assert 'specp' in keys


def test_panel_bins_only_the_particles_in_the_viewport():
    # The sample particles all sit in one place, so spread them out along x
    c_omp = data_loading.load_dataset(RUNS['v1']['Param'], 'c_omp')
    xe = np.arange(5.0) * c_omp
    # A region holding the first three electrons
    viewport = (('x', -0.5, 2.5), ('y', -1E9, 1E9))
    app = FakeApp('v1', viewport=viewport)
    graph, keys = run_panel(app, data={'xe': xe}, spect_source=1, show_ions=0, spect_quantity='energy')
    assert {'xe', 'ye'} <= set(keys)
    assert graph.prtl_counts[1] == 3
    assert graph.parent.last_phase_viewport == viewport
    # The viewport is part of the cache key, so another view bins again
    assert any(plot_axes.viewport_key(viewport) in key for key in app.DataDict if isinstance(key, str))


def test_panel_fits_work_on_particle_spectra():
    graph, keys = run_panel(FakeApp('v2'), spect_source=1, spect_quantity='momentum',
                            DoPowerLawFitElectron=True, SetTe=True, MeasureEpsE=True,
                            PowerLawElectronMin=1E-6, PowerLawElectronMax=1E6)
    assert graph.electron_temp[0].get_visible()


def test_species_are_binned_apart_for_velocity_components():
    rng = np.random.default_rng(3)
    n = 1000
    data = {k: rng.normal(0, 0.01, n) for k in ('ui', 'vi', 'wi')}
    data.update({k: rng.normal(0, 1.0, n) for k in ('ue', 've', 'we')})
    graph, keys = run_panel(FakeApp('v1'), data=data, spect_source=1, spect_quantity='ux',
                            set_xlim=False, set_ylim=False)
    (xi, ions), (xe, electrons) = graph.spectrum_data()
    # The narrow ion distribution gets bins of its own
    assert xi[-1] - xi[0] < 0.2 < xe[-1] - xe[0]
    assert graph.axes.get_xlim()[1] > 1


def test_refresh_follows_a_change_of_quantity():
    '''Moving from a step without saved spectra to one with them can change
    the quantity shown without the panel being drawn again.'''
    app = FakeApp('v1', spectra=False)
    graph, keys = run_panel(app, spect_source=0, spect_quantity='ux')
    assert graph.axes.get_xscale() == 'linear'
    app.PathDict['Spect'] = [RUNS['v1']['Spect']]
    app.load(graph.set_plot_keys())
    graph.LoadData()
    graph.refresh()
    assert graph.quantity() == 'momentum'
    assert graph.axes.get_xscale() == 'log'
    assert graph.axes.get_ylabel() == r'$p^4f(p)$'
