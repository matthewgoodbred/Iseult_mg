#!/usr/bin/env pythonw
import qt_compat as Tk
from qt_compat import ttk
import matplotlib
import theme
import numpy as np
import numpy.ma as ma
import new_cmaps
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as PathEffects
from scipy.special import kn # Modified Bessel function
from scipy.stats import linregress
from scipy.integrate import cumulative_trapezoid
import plot_axes
import phase_space
import prtl_spectra
def fit_range(dist, left, right, tol):
    """The indices [left, right) of `dist` to fit a power law over, moved
    inwards past bins where it is zero. searchsorted can put either one past
    the end of `dist`."""
    last = len(dist) - 1
    left, right = min(left, last), min(right, last)
    while left < last and np.abs(dist[left]) <= tol:
        left += 1
    while right > 0 and np.abs(dist[right]) <= tol:
        right -= 1
    return left, right


class SpectralPanel:
    # A dictionary of all of the parameters for this plot with the default parameters

    plot_param_dict = {'spectral_type': 0, #0 dn/dp, 1 = dn/dE
                       'twoD': 0, # Plot is not 2D
                       'show_ions': 1, # Include ion spectrum?
                       'show_electrons': 1, # Include electron Spectrum?
                       'rest_frame': False, # Show the data in the rest frame?
                       'set_ylim': True,
                       'set_xlim': True,
                       'x_min': 0.05,
                       'x_max': 200,
                       'spatial_x': False, # Important info for the main program
                       'spatial_y': False,
                       'show_legend': True, # Include legend?
                       'normalize_spectra': True, # To normalze the spectrum so it's integral = 1
                       'y_min': -6, # in logspace
                       'y_max': 0, # in logspace
                       'MeasureEpsP': False, #
                       'IonLeft': -10000.0,
                       'PowerLawIonMax': 10.0,
                       'GammaIonInjection': 1.0,
                       'DoPowerLawFitIon': False,
                       'DoPowerLawFitElectron': False,
                       'DelGami': 0.06,
                       'DelGame': 0.03,
                       'SetTi': False,
                       'PowerLawIonMin': 1.0,
                       'SetTe': False,
                       'GammaElectronInjection': 30.0,
                       'PowerLawElectronMin': 1.0,
                       'ElectronRight': 0.0,
                       'PrtlIntegrationRelative': True,
                       'PowerLawElectronMax': 10.0,
                       'ElectronLeft': -10000.0,
                       'IonRight': 0.0,
                       'MeasureEpsE': False,
                       'eNormalizer' : 0.,
                       'iNormalizer' : 0.,
                       'BoostedIons' : False, #Show a energy boosted ion plot to compare to electrons
                       'T_legend_loc':  'N/A', # location of temperature legend.
                       'PL_legend_loc': 'N/A',
                       'face_color': 'gainsboro', # lcation of power law legend
                       # 0 shows the spectra Tristan saved, 1 bins them from
                       # the particles. The particles are used anyway when a
                       # time step has no spectra saved.
                       'spect_source': 0,
                       # One of prtl_spectra.QUANTITIES; None falls back to
                       # 'spectral_type'.
                       'spect_quantity': None,
                       'prtl_bins': 100, # bins of a spectrum taken from the particles
                       # Bin only the particles in the zoomed 2D view
                       'filter_by_viewport': True}

    def __init__(self, parent, figwrapper):
        self.settings_window = None
        self.FigWrap = figwrapper
        self.parent = parent
        self.ChartTypes = self.FigWrap.PlotTypeDict.keys()
        self.chartType = self.FigWrap.chartType
        self.figure = self.FigWrap.figure
        self.PowerlawPworked = False
        self.PowerlawEworked = False
        if self.GetPlotParam('spectral_type') == 1:
            self.SetPlotParam('x_min', 0.0005, update_plot = False)
            self.SetPlotParam('x_max', 100, update_plot = False)

        # When the plot is initialized it will look to see if there are other spectral plots.
        self.spect_num = -1 #it will count itself so we have to correct for an off by one error.
        for i, j in self.parent.PanelPositions():
            if self.parent.SubPlotList[i][j].chartType == 'SpectraPlot':
                self.spect_num+=1

        self.dashes = self.parent.dashes_options[min(self.spect_num,len(self.parent.dashes_options)-1)]
        self.RegionFlag = True # Set to true if the region lines need to be written to a phase plot
        # The variables that store the eps_p & eps_e values
        self.eps_pVar = Tk.StringVar()
        self.eps_pVar.set('N/A')

        self.eps_eVar = Tk.StringVar()
        self.eps_eVar.set('N/A')

    def ChangePlotType(self, str_arg):
        self.FigWrap.ChangeGraph(str_arg)

    def has_spectra_file(self):
        '''Whether Tristan saved spectra for the current time step.'''
        paths = getattr(self.parent, 'PathDict', {}).get('Spect', [])
        step = self.parent.TimeStep.value - 1
        return 0 <= step < len(paths) and paths[step] is not None

    def from_particles(self):
        '''Whether the spectra are binned from the particles, which they are
        when asked to be or when no spectra were saved for this time step.'''
        return bool(self.GetPlotParam('spect_source')) or not self.has_spectra_file()

    def quantity(self):
        '''The quantity the spectrum is taken of, see prtl_spectra.QUANTITIES.'''
        return prtl_spectra.spectrum_quantity(self.GetPlotParam, self.from_particles())

    def uses_int_region(self):
        '''Whether the spectra are taken over the range in x set in the
        Measurements tab, which phase plots then mark.'''
        return not self.from_particles()

    def shown_species(self):
        '''The prtl_types shown: 0 for ions, 1 for electrons.'''
        return [prtl_type for prtl_type, param in ((0, 'show_ions'), (1, 'show_electrons'))
                if self.GetPlotParam(param)]

    def boost(self):
        '''The (Gamma, beta) of the Lorentz boost set in the main window, or
        None. Only a spectrum taken from the particles is boosted.'''
        if not self.parent.MainParamDict.get('DoLorentzBoost', False):
            return None
        return phase_space.boost_factors(self.parent.MainParamDict['GammaBoost'])

    def binned_quantity(self):
        '''The quantity the particles are binned in. Momentum spectra are made
        from the energy spectrum, as they are from the saved spectra.'''
        quantity = self.quantity()
        return 'energy' if quantity in prtl_spectra.FILE_QUANTITIES else quantity

    def viewport_filtered(self):
        return self.GetPlotParam('filter_by_viewport') and self.parent.is_viewport_zoomed()

    def momentum_keys(self, prtl_type):
        binned = self.binned_quantity()
        # 'energy' and 'beta' need all three components, as 'gamma' does.
        quantity = binned if binned in phase_space.QUANTITIES else 'gamma'
        return phase_space.momentum_keys_needed(prtl_type, (quantity,), self.boost() is not None)

    def set_plot_keys(self):
        '''A helper function that will insure that each hdf5 file will only be
        opened once per time step'''
        # First make sure that omega_plasma & istep is loaded so we can fix the
        # integrate over the specified regions

        if self.from_particles():
            self.arrs_needed = ['c_omp', 'istep', 'mi', 'me']
            # The region selected in a 2D panel can constrain any coordinate.
            axes = ['x', 'y', 'z'] if self.viewport_filtered() else []
            for prtl_type in self.shown_species():
                self.arrs_needed += self.momentum_keys(prtl_type)
                if axes:
                    self.arrs_needed += plot_axes.available_position_keys(self, prtl_type, axes)
            return self.arrs_needed

        self.arrs_needed = ['c_omp', 'istep', 'gamma', 'xsl', 'mi', 'me', 'gamma0']
        if self.GetPlotParam('rest_frame'):
            # Set the loading of the rest frame spectra
            self.arrs_needed.append('specerest')
            self.arrs_needed.append('specprest')
        else:
            # Load the normal spectra
            self.arrs_needed.append('spece')
            self.arrs_needed.append('specp')


        return self.arrs_needed

    def LoadData(self):
        self.c_omp = self.FigWrap.LoadKey('c_omp')
        self.istep = self.FigWrap.LoadKey('istep')
#        self.gamma0 = self.FigWrap.LoadKey('gamma0')[0]
        self.massRatio = self.FigWrap.LoadKey('mi')/self.FigWrap.LoadKey('me')

        # Select the x-range from which to take the spectra
        self.e_left_loc = self.GetPlotParam('ElectronLeft')
        self.e_right_loc = self.GetPlotParam('ElectronRight')

        if self.GetPlotParam('PrtlIntegrationRelative'):
            self.e_left_loc += self.parent.shock_loc
            self.e_right_loc += self.parent.shock_loc


        self.i_left_loc = self.GetPlotParam('IonLeft')
        self.i_right_loc = self.GetPlotParam('IonRight')

        if self.GetPlotParam('PrtlIntegrationRelative'):
            self.i_left_loc += self.parent.shock_loc
            self.i_right_loc += self.parent.shock_loc

        if self.from_particles():
            self.LoadFromParticles()
            return

        self.xsl = self.FigWrap.LoadKey('xsl')/self.c_omp
        # Load gamma-1 of the spectra
        self.gamma = self.FigWrap.LoadKey('gamma')
        self.keyname = 'spectra_data'
        if self.GetPlotParam('normalize_spectra'):
            self.keyname +='_normalized_'

        if self.GetPlotParam('rest_frame'):
            self.keyname +='in_rest_frame'

        # A list that will make sure that the data has the same int region
        self.region_args = list([self.e_left_loc, self.e_right_loc, self.i_left_loc, self.i_right_loc])

        is_loaded = False
        if self.keyname in self.parent.DataDict.keys():
            # make sure it is integrating over the correct region.
            if np.all(self.region_args == self.parent.DataDict[self.keyname][-1]):
                is_loaded = True

                #unpack the values
                self.gamma, self.edist, self.pdist, self.momentum, self.momedist, self.mompdist, region_args = self.parent.DataDict[self.keyname]

        if not is_loaded:

            # Calculate the momentum := gamma*beta
            #  NOTE: self.gamma is actually the real lorentz factor, gamma, minus 1

            self.momentum=np.sqrt((self.gamma+1)**2-1.)

            if self.GetPlotParam('rest_frame'):
                self.spece = np.copy(self.FigWrap.LoadKey('specerest'))
                self.specp = np.copy(self.FigWrap.LoadKey('specprest'))
            else:
                self.spece = np.copy(self.FigWrap.LoadKey('spece'))
                self.specp = np.copy(self.FigWrap.LoadKey('specp'))


            # In output.F90, spece (specp) is defined by the number of electons (ions)
            # divided by gamma in each logrithmic energy bin. So we multiply by gamma.

            for i in range(len(self.xsl)):
                self.spece[:,i] *= self.gamma
                self.specp[:,i] *= self.gamma

            ###############################
            ###### energy spectra, f=(dN/dE)/N
            ###############################
            self.dgamma = np.empty(len(self.gamma))
            delta=np.log10(self.gamma[-1]/self.gamma[0])/len(self.gamma)
            for i in range(len(self.dgamma)):
                self.dgamma[i]=self.gamma[i]*(10**delta-1.)

            eL = self.xsl.searchsorted(self.e_left_loc)
            eR = self.xsl.searchsorted(self.e_right_loc, side='right')

            iL = self.xsl.searchsorted(self.i_left_loc)
            iR = self.xsl.searchsorted(self.i_right_loc, side='right')

            if iL >= iR:
                iL = iR
                iR += 1
            if eL >= eR:
                eL = eR
                eR += 1

            # energy distribution, f(E)=(dn/dE)/N
            self.fe=np.empty(len(self.gamma))
            self.fp=np.empty(len(self.gamma))


            norme = np.ones(len(self.xsl))
            normp = np.ones(len(self.xsl))

            # total particles in each linear x bin
            for i in range(len(norme)):
                norme[i]=sum(self.spece[:,i])
                normp[i]=sum(self.specp[:,i])

            for k in range(len(self.fe)):
                self.fe[k]=sum(self.spece[k][eL:eR])
                self.fp[k]=sum(self.specp[k][iL:iR])

            if sum(norme[eL:eR]) > 0:
                if self.GetPlotParam('normalize_spectra'):
                    self.fe *= 1.0/sum(norme[eL:eR])

                self.edist=np.copy(self.fe)
                self.fe *= self.dgamma**(-1)
                self.femom=self.fe/(4*np.pi*self.momentum)/(self.gamma+1)
                self.momedist=self.femom*self.momentum**4

            else:
                print('RUNTIME WARNING: spectra.py can\'t find the electrons in the integration region, spectra will be incorrect')
                self.edist = 1E-200*np.ones(len(self.fe))
                self.momedist = 1E-200*np.ones(len(self.fe))

            if sum(normp[iL:iR]) > 0:
                if self.GetPlotParam('normalize_spectra'):
                    self.fp *= 1.0/sum(normp[iL:iR])

                self.pdist=np.copy(self.fp)
                self.fp *= self.dgamma**(-1)
                self.fpmom=self.fp/(4*np.pi*self.momentum)/(self.gamma+1)
                self.mompdist=self.fpmom*self.momentum**4

            else:
                print('RUNTIME WARNING: spectra.py can\'t find ions in the integration region, spectra will be incorrect')
                self.pdist = 1E-200*np.ones(len(self.fp))
                self.mompdist = 1E-200*np.ones(len(self.fp))

            self.parent.DataDict[self.keyname] = self.gamma, self.edist, self.pdist, self.momentum, self.momedist, self.mompdist, self.region_args

    def LoadFromParticles(self):
        '''Bin the spectra of the shown species from the particles, keeping
        only those in the zoomed 2D view if asked to.'''
        self.viewport = None
        if self.viewport_filtered():
            self.viewport = self.parent.get_active_viewport()
            if self.viewport is not None:
                self.parent.last_phase_viewport = self.viewport

        binned = self.binned_quantity()
        boost = self.boost()
        species = self.shown_species()
        n_bins = max(int(self.GetPlotParam('prtl_bins')), 1)
        normalize = self.GetPlotParam('normalize_spectra')
        stride = int(self.parent.MainParamDict['PrtlStride'])

        keyname = 'prtl_spectra_' + binned + '_' + str(n_bins) + '_'
        keyname += ''.join('ie'[t] for t in species) + '_stride' + str(stride)
        if normalize:
            keyname += '_normalized'
        if boost is not None:
            keyname += '_boosted_' + str(self.parent.MainParamDict['GammaBoost'])
        keyname += plot_axes.viewport_key(self.viewport)

        if keyname not in self.parent.DataDict:
            samples = {prtl_type: self.particle_values(prtl_type, binned, boost)
                       for prtl_type in species}
            log = prtl_spectra.is_log(binned)
            # Momentum and energy spectra share their bins, as the saved ones
            # do, which the fits rely on. The others are binned per species,
            # since the ions' and electrons' ranges can be far apart.
            if binned == 'energy':
                shared = prtl_spectra.bin_edges(list(samples.values()), n_bins, log)
            centres, dists, counts = {}, {}, {}
            for prtl_type in (0, 1):
                values = samples.get(prtl_type)
                if binned == 'energy':
                    edges = shared
                else:
                    edges = prtl_spectra.bin_edges([] if values is None else [values], n_bins, log)
                centres[prtl_type] = prtl_spectra.bin_centres(edges, log)
                if values is None or len(values) == 0:
                    # As the saved spectra are when a species is not found
                    dists[prtl_type] = 1E-200*np.ones(n_bins)
                    counts[prtl_type] = 0
                    continue
                # Unnormalized, a particle stands for the `stride` it was picked from
                scale = 1.0/len(values) if normalize else float(stride)
                dists[prtl_type], _ = prtl_spectra.density(values, edges, scale)
                counts[prtl_type] = len(values)
            self.parent.DataDict[keyname] = centres, dists, counts

        centres, dists, self.prtl_counts = self.parent.DataDict[keyname]
        if binned == 'energy':
            self.gamma = centres[0]
            self.momentum = np.sqrt((self.gamma+1)**2-1.)
            self.pdist, self.mompdist = prtl_spectra.energy_spectrum(dists[0], self.gamma)
            self.edist, self.momedist = prtl_spectra.energy_spectrum(dists[1], self.gamma)
        else:
            self.qxp, self.qxe = centres[0], centres[1]
            # A log-binned spectrum is shown as q dN/dq, so equal areas under
            # it on a log axis hold equal numbers of particles.
            log = prtl_spectra.is_log(binned)
            self.qp = dists[0]*(self.qxp if log else 1.0)
            self.qe = dists[1]*(self.qxe if log else 1.0)

    def particle_values(self, prtl_type, quantity, boost):
        '''The `quantity` of each particle of `prtl_type` that is selected.'''
        # A stride that leaves a single particle hands back a scalar.
        def load(key):
            return np.atleast_1d(self.FigWrap.LoadKey(key))

        n_prtls = len(load(self.momentum_keys(prtl_type)[0]))

        def positions(axis):
            try:
                coord = load(plot_axes.PRTL_POS_KEYS[prtl_type][axis])
            except KeyError:
                return None
            if coord.ndim != 1 or coord.shape[0] != n_prtls:
                return None
            return coord / self.c_omp

        quantities = phase_space.ParticleQuantities(load, positions, prtl_type, boost)
        values = np.asarray(prtl_spectra.values_of(quantities, quantity), dtype=float)
        keep = np.isfinite(values)
        for axis, low, high in (self.viewport or ()):
            coord = quantities(axis) if axis is not None else None
            if coord is None:
                continue
            keep &= (coord >= low) & (coord <= high)
        return values[keep]

    def sampling_description(self):
        '''A sentence saying where the spectra come from.'''
        if not self.from_particles():
            return 'Using the spectra saved by Tristan, over the x range set in the Measurements tab.'
        source = 'No spectra were saved for this time step, so binning the particles. ' \
            if not self.has_spectra_file() else ''
        counts = getattr(self, 'prtl_counts', None)
        if counts:
            names = ('ions', 'electrons')
            source += 'Binned ' + ' and '.join(f'{counts[t]:,} {names[t]}' for t in self.shown_species()) + '. '
        if not self.GetPlotParam('filter_by_viewport'):
            return source + 'Using every particle in the domain.'
        viewport = getattr(self, 'viewport', None)
        if not viewport:
            return source + 'Using every particle. Zoom a 2D panel to use only the particles it shows.'
        parts = [f'{axis} ∈ [{low:.4g}, {high:.4g}]' for axis, low, high in viewport if axis is not None]
        return source + 'Using the particles in the zoomed view: ' + ', '.join(parts)

    def spectrum_data(self):
        '''The ((x, ion spectrum), (x, electron spectrum)) drawn.'''
        quantity = self.quantity()
        if quantity == 'momentum':
            return (self.momentum, self.mompdist), (self.momentum, self.momedist)
        if quantity == 'energy':
            return (self.gamma, self.pdist), (self.gamma, self.edist)
        return (self.qxp, self.qp), (self.qxe, self.qe)

    def set_limits(self):
        '''Apply the limits set in the settings window, or fit the spectra shown.'''
        if self.GetPlotParam('set_xlim'):
            self.axes.set_xlim(self.GetPlotParam('x_min'), self.GetPlotParam('x_max'))
        if self.GetPlotParam('set_ylim'):
            self.axes.set_ylim(10**self.GetPlotParam('y_min'), 10**self.GetPlotParam('y_max'))
        if self.GetPlotParam('set_xlim') and self.GetPlotParam('set_ylim'):
            return
        ions, electrons = self.spectrum_data()
        shown = [(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
                 for (x, y), param in ((ions, 'show_ions'), (electrons, 'show_electrons'))
                 if self.GetPlotParam(param)]
        # The 1E-200 that stands in for a missing species is not data.
        found = [np.isfinite(y) & (y > 1E-150) for x, y in shown]
        if not any(np.any(f) for f in found):
            return
        if not self.GetPlotParam('set_xlim'):
            xs = np.concatenate([x[f] for (x, y), f in zip(shown, found)])
            low, high = xs.min(), xs.max()
            if self.axes.get_xscale() == 'log':
                self.axes.set_xlim(low/1.2, high*1.2)
            else:
                pad = 0.02*(high - low) if high > low else 0.5
                self.axes.set_xlim(low - pad, high + pad)
        if not self.GetPlotParam('set_ylim'):
            ys = np.concatenate([y[f] for (x, y), f in zip(shown, found)])
            high = ys.max()*2
            self.axes.set_ylim(max(ys.min()/2, high*1E-8), high)

    def draw(self):
        self.RegionFlag = True
        # Set the tick color
        tick_color = theme.fg()
        # Create a gridspec to handle spacing better
        self.gs = gridspec.GridSpecFromSubplotSpec(100,100, subplot_spec = self.parent.CellSpec(self.FigWrap.pos))#, bottom=0.2,left=0.1,right=0.95, top = 0.95)

        self.axes = self.figure.add_subplot(self.gs[self.parent.axes_extent[0]:self.parent.axes_extent[1], self.parent.axes_extent[2]:self.parent.axes_extent[3]])

        quantity = self.quantity()
        # The fits and markers below are placeholders refresh fills in.
        (x, ion_dist), (xe, electron_dist) = self.spectrum_data()

        self.ion_spect = self.axes.plot(x, ion_dist, color = self.parent.ion_color)
        if not self.GetPlotParam('show_ions'):
            self.ion_spect[0].set_visible(False)
        self.boostedIonSpect = self.axes.plot(x, ion_dist, color = self.parent.ion_color, ls='-.')
        if not self.GetPlotParam('BoostedIons'):
            self.boostedIonSpect[0].set_visible(False)
        self.ion_temp = self.axes.plot(x, ion_dist,
                                       color = self.parent.ion_fit_color,
                                       linestyle = '--', linewidth = 1.5) # a placeholder

        # See if we want to plot the electron temperature
        if not self.GetPlotParam('SetTi'):
            self.ion_temp[0].set_visible(False)

         # a placeholder
        self.PLP = self.axes.plot(x, ion_dist,
                                        color = self.parent.ion_fit_color,
                                        linestyle = ':', linewidth = 1.5)
        self.PLP[0].set_visible(False)


        self.electron_spect = self.axes.plot(xe, electron_dist, color = self.parent.electron_color)
        if not self.GetPlotParam('show_electrons'):
            self.electron_spect[0].set_visible(False)

        # a placeholder
        self.electron_temp =  self.axes.plot(xe, electron_dist,
                                            color = self.parent.electron_fit_color,
                                            linestyle = '--', linewidth = 1.5)
        if not self.GetPlotParam('SetTe'):
            self.electron_temp[0].set_visible(False)

        # a placeholder
        self.electron_Einj =  self.axes.axvline(0, color = self.parent.electron_fit_color,
                                            linestyle = '-.', linewidth = 1.5)
        if not self.GetPlotParam('MeasureEpsE'):
            self.electron_Einj.set_visible(False)


        # a placeholder
        self.ion_Einj =  self.axes.axvline(0, color = self.parent.ion_fit_color,
                                            linestyle = '-.', linewidth = 1.5)
        if not self.GetPlotParam('MeasureEpsP'):
            self.ion_Einj.set_visible(False)

        self.PLE = self.axes.plot(xe, electron_dist,
                                  color = self.parent.electron_fit_color,
                                  linestyle = ':', linewidth = 1.5)
        self.PLE[0].set_visible(False)

        self.set_axes_for(quantity)
        self.axes.set_yscale("log")

        if int(matplotlib.__version__[0]) < 2:
            self.axes.set_axis_bgcolor(self.GetPlotParam('face_color'))
        else:
            self.axes.set_facecolor(theme.axes_face(self.GetPlotParam('face_color')))

        self.axes.tick_params(labelsize = self.parent.MainParamDict['NumFontSize'], color=tick_color)

        self.refresh()

    def refresh(self):
        self.RegionFlag = True
        # First let set the dashes
        self.ion_spect[0].set_dashes(self.dashes)
        self.electron_spect[0].set_dashes(self.dashes)


        ############
        #
        # First we'll calculate eps_e or eps_e
        #
        ############

        quantity = self.quantity()
        if quantity != getattr(self, 'drawn_quantity', quantity):
            # A step with no spectra saved can show a quantity the saved
            # spectra of the step drawn before could not.
            self.set_axes_for(quantity)
        self.PowerlawPworked = False
        self.PowerlawEworked = False
        if self.GetPlotParam('MeasureEpsP') and quantity in prtl_spectra.FILE_QUANTITIES:
            eps_p = self.measure_eps(self.pdist, self.GetPlotParam('GammaIonInjection'), 'proton')
            self.eps_pVar.set('%.6f' % eps_p)
        else:
            self.eps_pVar.set('N/A')

        if self.GetPlotParam('MeasureEpsE') and quantity in prtl_spectra.FILE_QUANTITIES:
            eps_e = self.measure_eps(self.edist, self.GetPlotParam('GammaElectronInjection'), 'electron')
            self.eps_eVar.set('%.6f' % eps_e)
        else:
            self.eps_eVar.set('N/A')
        if quantity == 'momentum': #Show the momentum dist
            if self.GetPlotParam('show_ions'):
                self.ion_spect[0].set_data(self.momentum, self.mompdist)
                if self.GetPlotParam('BoostedIons'):
                    self.boostedIonSpect[0].set_data(self.momentum*self.massRatio, self.mompdist*self.massRatio)
                if self.GetPlotParam('MeasureEpsP'):
                    self.ion_Einj.set_visible(True)
                    self.ion_Einj.set_xdata([np.sqrt((self.GetPlotParam('GammaIonInjection')+1)**2-1.),np.sqrt((self.GetPlotParam('GammaIonInjection')+1)**2-1.)])
                else:
                    self.ion_Einj.set_visible(False)
                if self.GetPlotParam('SetTi'):
                    self.ion_temp[0].set_visible(True)
                    if self.GetPlotParam('DelGami') >= 0.013:
                        aconst = 1/(self.GetPlotParam('DelGami')*np.exp(1.0/self.GetPlotParam('DelGami')*kn(2, 1.0/self.GetPlotParam('DelGami'))))
                    else:
                        aconst = np.sqrt(2/np.pi)/self.GetPlotParam('DelGami')**1.5
                        aconst -= 15.0/(4.*np.sqrt(self.GetPlotParam('DelGami'))*np.sqrt(2*np.pi))
                        aconst += (345*np.sqrt(self.GetPlotParam('DelGami')))/(64.*np.sqrt(2*np.pi))
                        aconst -= (3285*self.GetPlotParam('DelGami')**1.5)/(512.*np.sqrt(2*np.pi))
                        aconst += (95355*self.GetPlotParam('DelGami')**2.5)/(16384.*np.sqrt(2*np.pi))
                        aconst -= (232065*self.GetPlotParam('DelGami')**3.5)/(131072.*np.sqrt(2*np.pi))

                    fpmommax = self.momentum**4*aconst*(self.gamma+1.0)*np.sqrt((self.gamma+1.0)**2-1)
                    fpmommax *= np.exp(-self.gamma/self.GetPlotParam('DelGami'))/(4*np.pi*self.momentum)/(self.gamma+1.0)
                    fpmommax *= 10**self.GetPlotParam('iNormalizer')
                    self.ion_temp[0].set_data(self.momentum, fpmommax)

                else:
                    self.ion_temp[0].set_visible(False)

                self.PowerlawPworked = False
                self.PLP[0].set_visible(False)
                if self.GetPlotParam('DoPowerLawFitIon'):

                    # Find the part of the spectrum chosen by the fitting
                    #first convert to
                    mompleft = np.sqrt((self.GetPlotParam('PowerLawIonMin')+1)**2-1)
                    mompright = np.sqrt((self.GetPlotParam('PowerLawIonMax')+1.)**2-1.)
                    impLeft = self.momentum.searchsorted(mompleft)
                    impRight = self.momentum.searchsorted(mompright, side='Right')

                    # a while loop to make sure that the program won't mess up if mompdist == 0
                    impLeft, impRight = fit_range(self.mompdist, impLeft, impRight, 1E-10)

                    if impRight>impLeft:
                        self.pslope, self.pintercept, pr_value, pp_value, pstderr = linregress(np.log(self.momentum[impLeft:impRight]), np.log(self.mompdist[impLeft:impRight]))

                        if np.isnan(self.pslope) == False and np.isnan(self.pintercept) == False:
                            self.PowerlawPworked = True
                            self.PLP[0].set_data(self.momentum, np.exp(self.pintercept)*self.momentum**self.pslope)
                            self.PLP[0].set_visible(True)

            if self.GetPlotParam('show_electrons'):
                self.electron_spect[0].set_data(self.momentum, self.momedist)
                if self.GetPlotParam('MeasureEpsE'):
                    self.electron_Einj.set_visible(True)
                    self.electron_Einj.set_xdata([np.sqrt((self.GetPlotParam('GammaElectronInjection')+1)**2-1.),np.sqrt((self.GetPlotParam('GammaElectronInjection')+1)**2-1.)])
                else:
                    self.electron_Einj.set_visible(False)

                if self.GetPlotParam('SetTe'):
                    self.electron_temp[0].set_visible(True)

                    self.delgame0=self.GetPlotParam('DelGame')*self.FigWrap.LoadKey('mi')/self.FigWrap.LoadKey('me')
                    if self.delgame0 >= 0.013:
                        aconst = 1/(self.delgame0*np.exp(1.0/self.delgame0)*kn(2, 1.0/self.delgame0))
                    else:
                        aconst = np.sqrt(2/np.pi)/self.delgame0**1.5
                        aconst -= 15.0/(4.*np.sqrt(self.delgame0)*np.sqrt(2*np.pi))
                        aconst += (345*np.sqrt(self.delgame0))/(64.*np.sqrt(2*np.pi))
                        aconst -= (3285*self.delgame0**1.5)/(512.*np.sqrt(2*np.pi))
                        aconst += (95355*self.delgame0**2.5)/(16384.*np.sqrt(2*np.pi))
                        aconst -= (232065*self.delgame0**3.5)/(131072.*np.sqrt(2*np.pi))

                    femommax = self.momentum**4*aconst*(self.gamma+1.0)*np.sqrt((self.gamma+1.0)**2-1)
                    femommax *= np.exp(-self.gamma/self.delgame0)/(4*np.pi*self.momentum)/(self.gamma+1.0)
                    femommax *= 10**self.GetPlotParam('eNormalizer')
                    self.electron_temp[0].set_data(self.momentum, femommax)


                else:
                    self.electron_temp[0].set_visible(False)

                # Now the power-law
                self.PowerlawEworked = False
                self.PLE[0].set_visible(False)
                if self.GetPlotParam('DoPowerLawFitElectron'):


                    # Find the part of the spectrum chosen by the fitting
                    #first convert to
                    momeleft = np.sqrt((self.GetPlotParam('PowerLawElectronMin')+1)**2-1)
                    momeright = np.sqrt((self.GetPlotParam('PowerLawElectronMax')+1.)**2-1.)
                    imeLeft = self.momentum.searchsorted(momeleft)
                    imeRight = self.momentum.searchsorted(momeright, side='Right')

                    # a while loop to make sure that the program won't mess up if momedist == 0
                    imeLeft, imeRight = fit_range(self.momedist, imeLeft, imeRight, 1E-14)


                    if imeRight>imeLeft:
                        self.eslope, self.eintercept, r_value, p_value, stderr = linregress(np.log(self.momentum[imeLeft:imeRight]), np.log(self.momedist[imeLeft:imeRight]))

                        if np.isnan(self.eslope) == False and np.isnan(self.eintercept) == False:
                            self.PowerlawEworked = True
                            self.PLE[0].set_data(self.momentum, np.exp(self.eintercept)*self.momentum**self.eslope)
                            self.PLE[0].set_visible(True)


        #####
        #
        # The momentum section is done, now we see what happens if we use energy spectra instead
        #
        #####


        if quantity == 'energy': #Show the energy dist
            if self.GetPlotParam('show_electrons'):
                self.electron_spect[0].set_data(self.gamma, self.edist)
                if self.GetPlotParam('MeasureEpsE'):
                    self.electron_Einj.set_visible(True)
                    self.electron_Einj.set_xdata([self.GetPlotParam('GammaElectronInjection'),self.GetPlotParam('GammaElectronInjection')])
                else:
                    self.electron_Einj.set_visible(False)


                # The temperature
                if self.GetPlotParam('SetTe'):
                    self.electron_temp[0].set_visible(True)
                    self.delgame0=self.GetPlotParam('DelGame')*self.FigWrap.LoadKey('mi')/self.FigWrap.LoadKey('me')
                    if self.delgame0 >= 0.013:
                        aconst = 1/(self.delgame0*np.exp(1.0/self.delgame0)*kn(2, 1.0/self.delgame0))
                    else:
                        aconst = np.sqrt(2/np.pi)/self.delgame0**1.5
                        aconst -= 15.0/(4.*np.sqrt(self.delgame0)*np.sqrt(2*np.pi))
                        aconst += (345*np.sqrt(self.delgame0))/(64.*np.sqrt(2*np.pi))
                        aconst -= (3285*self.delgame0**1.5)/(512.*np.sqrt(2*np.pi))
                        aconst += (95355*self.delgame0**2.5)/(16384.*np.sqrt(2*np.pi))
                        aconst -= (232065*self.delgame0**3.5)/(131072.*np.sqrt(2*np.pi))

                    femax = aconst*self.gamma*(self.gamma+1.0)*np.sqrt((self.gamma+1.0)**2-1)
                    femax *= np.exp(-self.gamma/self.delgame0)
                    femax *= 10**self.GetPlotParam('eNormalizer')
                    self.electron_temp[0].set_data(self.gamma, femax)

                else:
                    self.electron_temp[0].set_visible(False)

                # the power-law
                self.PowerlawEworked = False
                self.PLE[0].set_visible(False)

                if self.GetPlotParam('DoPowerLawFitElectron'):
                    # Find the part of the spectrum chosen by the fitting
                    #first convert to
                    ieLeft = self.gamma.searchsorted(self.GetPlotParam('PowerLawElectronMin'))
                    ieRight = self.gamma.searchsorted(self.GetPlotParam('PowerLawElectronMax'), side='Right')
                    if ieLeft == len(self.gamma):
                        ieLeft -= 1

                    if ieRight == len(self.gamma):
                        ieRight -= 1
                    # a while loop to make sure that the program won't mess up if momedist == 0
                    ieLeft, ieRight = fit_range(self.edist, ieLeft, ieRight, 1E-14)

                    if ieRight>ieLeft:
                        self.eslope, self.eintercept, er_value, ep_value, estderr = linregress(np.log(self.gamma[ieLeft:ieRight]), np.log(self.edist[ieLeft:ieRight]))

                        if np.isnan(self.eslope) == False and np.isnan(self.eintercept) == False:
                            self.PowerlawEworked = True

                            self.PLE[0].set_data(self.gamma, np.exp(self.eintercept)*self.gamma**self.eslope)
                            self.PLE[0].set_visible(True)

            if self.GetPlotParam('show_ions'):
                self.ion_spect[0].set_data(self.gamma, self.pdist)
                if self.GetPlotParam('BoostedIons'):
                    self.boostedIonSpect[0].set_data(self.gamma*self.massRatio, self.pdist)
                if self.GetPlotParam('MeasureEpsP'):
                    self.ion_Einj.set_visible(True)
                    self.ion_Einj.set_xdata([self.GetPlotParam('GammaIonInjection'),self.GetPlotParam('GammaIonInjection') ])
                else:
                    self.ion_Einj.set_visible(False)

                if self.GetPlotParam('SetTi'):
                    self.ion_temp[0].set_visible(True)
                    if self.GetPlotParam('DelGami') >= 0.013:
                        aconst = 1/(self.GetPlotParam('DelGami')*np.exp(1.0/self.GetPlotParam('DelGami'))*kn(2, 1.0/self.GetPlotParam('DelGami')))
                    else:
                        aconst = np.sqrt(2/np.pi)/self.GetPlotParam('DelGami')**1.5
                        aconst -= 15.0/(4.*np.sqrt(self.GetPlotParam('DelGami'))*np.sqrt(2*np.pi))
                        aconst += (345*np.sqrt(self.GetPlotParam('DelGami')))/(64.*np.sqrt(2*np.pi))
                        aconst -= (3285*self.GetPlotParam('DelGami')**1.5)/(512.*np.sqrt(2*np.pi))
                        aconst += (95355*self.GetPlotParam('DelGami')**2.5)/(16384.*np.sqrt(2*np.pi))
                        aconst -= (232065*self.GetPlotParam('DelGami')**3.5)/(131072.*np.sqrt(2*np.pi))

                    fpmax = aconst*self.gamma*(self.gamma+1.0)*np.sqrt((self.gamma+1.0)**2-1)
                    fpmax *= np.exp(-self.gamma/self.GetPlotParam('DelGami'))
                    fpmax *= 10**self.GetPlotParam('iNormalizer')
                    self.ion_temp[0].set_data(self.gamma, fpmax)
                else:
                    self.ion_temp[0].set_visible(False)
                self.PowerlawPworked = False
                if not self.GetPlotParam('DoPowerLawFitIon'):
                    self.PLP[0].set_visible(False)
                else:
                    # Find the part of the spectrum chosen by the fitting
                    iepLeft = self.gamma.searchsorted(self.GetPlotParam('PowerLawIonMin'))
                    iepRight = self.gamma.searchsorted(self.GetPlotParam('PowerLawIonMax'), side='Right')

                    # a while loop to make sure that the program won't mess up if mompdist == 0
                    iepLeft, iepRight = fit_range(self.pdist, iepLeft, iepRight, 1E-14)

                    if iepRight>iepLeft:
                        self.pslope, self.pintercept, per_value, pep_value, pestderr = linregress(np.log(self.gamma[iepLeft:iepRight]), np.log(self.pdist[iepLeft:iepRight]))
                        if np.isnan(self.pslope) == False and np.isnan(self.pintercept) == False:
                            self.PowerlawPworked = True
                            self.PLP[0].set_data(self.gamma, np.exp(self.pintercept)*self.gamma**self.pslope)
                            self.PLP[0].set_visible(True)

        if quantity not in prtl_spectra.FILE_QUANTITIES:
            self.refresh_distribution()

        self.set_limits()
        if self.settings_window is not None:
            self.settings_window.UpdateSampling()

        if self.GetPlotParam('show_legend'):
            self.MakeLegend()

    def set_axes_for(self, quantity):
        '''The scale and labels of the axes showing a spectrum of `quantity`.'''
        self.drawn_quantity = quantity
        self.axes.set_xscale("log" if prtl_spectra.is_log(quantity) else "linear")
        boosted = self.from_particles() and self.boost() is not None
        xlabel, ylabel = prtl_spectra.axis_labels(quantity, boosted)
        if quantity == 'energy':
            xpad, ypad = -2, 0
        else:
            xpad, ypad = self.parent.MainParamDict['xLabelPad'], self.parent.MainParamDict['yLabelPad']
        self.axes.set_xlabel(xlabel, labelpad = xpad, color = theme.fg(), size = self.parent.MainParamDict['AxLabelSize'])
        self.axes.set_ylabel(ylabel, labelpad = ypad, color = theme.fg(), size = self.parent.MainParamDict['AxLabelSize'])

    def refresh_distribution(self):
        '''Show the distribution of a quantity other than momentum or energy,
        which has no fits or measurements.'''
        for line in (self.ion_temp[0], self.electron_temp[0], self.PLP[0], self.PLE[0],
                     self.boostedIonSpect[0], self.ion_Einj, self.electron_Einj):
            line.set_visible(False)
        self.ion_spect[0].set_data(self.qxp, self.qp)
        self.electron_spect[0].set_data(self.qxe, self.qe)

    def measure_eps(self, energy_dist, e_inj, prtl_type):
        injloc=self.gamma.searchsorted(e_inj)

        if injloc >= len(energy_dist)-1:
            return 0.0

        else:
            '''
            HERE is a trapezoidal integration in logspace not using anymore
            because it goes bad when energy_dist is zero. I'm leaving it in, commented out in case it is
            valuable later.
            # do a cummulative
            LogY = np.log(energy_dist[e_injloc-1:])
            # Make all values where LogY ==-inf == -1E4 effectively set them to zero
            LogY[np.isinf(LogY)] = -1E4
            LogX = np.log(self.gamma[e_injloc-1:])
            dLogY = np.diff(LogY)
            dLogX = np.diff(LogX)
            dF = np.exp(LogY[:-1]+LogX[:-1])
            dF *= dLogX*(np.exp(dLogX+dLogY)-1)
            dF *= (dLogX+dLogY)**(-1)
            endSumF = np.cumsum(dF[::-1])[::-1]
            '''
            # Do a reverse cummulative trapz integration over the energy_dist
            endSum =  cumulative_trapezoid(energy_dist[::-1],self.gamma[::-1])[::-1]
            endSum *= -1

            logF = np.nan

            if injloc ==0:
                logF = np.log(endSum[0])
            else:
                # The answer we want will be between the [injloc-1] and [injloc] place in
                # endSumF We do linear interpolation in logspace to find the answer
                logY_left = np.log(endSum[injloc-1])
                logY_right = np.log(endSum[injloc])
                logX_left = np.log(self.gamma[injloc-1])
                logX_right = np.log(self.gamma[injloc])
                # do the linear interpolation in logspace
                logF = np.log(e_inj)-logX_left
                logF *= (logX_right-logX_left)**(-1)
                logF *= logY_right-logY_left
                logF += logY_left

            # Now calculate the eps
            if prtl_type == 'electron':
                psum = np.trapz(self.pdist,self.gamma)
                return np.exp(logF)/psum * self.FigWrap.LoadKey('me')/self.FigWrap.LoadKey('mi')
            else:
                return np.exp(logF)/endSum[0]

    def GetPlotParam(self, keyname):
        return self.FigWrap.GetPlotParam(keyname)

    def SetPlotParam(self, keyname, value, update_plot = True, NeedsRedraw = False):#, refresh = False):
        self.FigWrap.SetPlotParam(keyname, value, update_plot = update_plot, NeedsRedraw = NeedsRedraw)
        #if refresh == True:
        #    self.refresh()
        #    self.parent.canvas.draw()
        #    self.parent.canvas.get_tk_widget().update_idletasks()

    def MakeLegend(self):
        ''' A helper function to make the legend'''
        # First make the temperature legend
        Tlegend_handles = []
        Tlegend_labels = []
        # check if the legend already exists. It it does, we need to remove it.

        try:
            self.legT.remove()
        except:
            pass


        fits = self.quantity() in prtl_spectra.FILE_QUANTITIES
        if self.GetPlotParam('show_electrons') and self.GetPlotParam('SetTe') and fits:
            Tlegend_handles.append(self.electron_temp[0])
            tmpstr = '%.3f' % self.delgame0
            Tlegend_labels.append(r'$T_e\ = $' +  ' ' + tmpstr + ' ' + r'$m_e c^2$')
        if self.GetPlotParam('show_ions') and self.GetPlotParam('SetTi') and fits:
            Tlegend_handles.append(self.ion_temp[0])
            tmpcon =self.GetPlotParam('DelGami')*self.FigWrap.LoadKey('mi')/self.FigWrap.LoadKey('me')
            tmpstr = '%.3f' % tmpcon
            Tlegend_labels.append(r'$T_p\ = $' +  ' ' + tmpstr + ' ' + r'$m_e c^2$')


        # now make the power-fit legend
        legend_handles = []
        legend_labels = []
        if self.GetPlotParam('show_electrons') and self.PowerlawEworked:
            legend_handles.append(self.PLE[0])
            if self.quantity() == 'momentum':
                tmpnum = 4.0-self.eslope
                tmpstr = '%.1f' % tmpnum
            else:
                tmpnum = 1-self.eslope
                tmpstr = '%.1f' % tmpnum
            legend_labels.append(r'$\delta_e\ = $' +  ' ' + tmpstr)
        if self.GetPlotParam('show_ions') and self.PowerlawPworked:
            legend_handles.append(self.PLP[0])
            if self.quantity() == 'momentum':
                tmpnum = 4.0 - self.pslope
                tmpstr = '%.1f' % tmpnum
            else:
                tmpnum = 1-self.pslope
                tmpstr = '%.1f' % tmpnum

            legend_labels.append(r'$\delta_p\ = $' +  ' ' + tmpstr)


        # Draw the legend, there is a complication here because each plot can only have one legend.
        #if len(Tlegend_handles)> 0 and len(legend_handles) == 0:
        #    self.legT = self.axes.legend(Tlegend_handles, Tlegend_labels, framealpha = .05, fontsize = 11, loc = 'upper left')
        #    self.legT.get_frame().set_facecolor('k')
        #    self.legT.get_frame().set_linewidth(0.0)

        if len(Tlegend_handles) > 0:
            self.legT = self.axes.legend(Tlegend_handles, Tlegend_labels, framealpha = .05, fontsize = self.parent.MainParamDict['legendLabelSize'], loc = 2)
            self.legT.get_frame().set_facecolor('k')
            self.legT.get_frame().set_linewidth(0.0)
            self.legT.set_draggable(True, update = 'loc')
            if self.GetPlotParam('T_legend_loc') != 'N/A':
                tmp_tup = float(self.GetPlotParam('T_legend_loc').split()[0]),float(self.GetPlotParam('T_legend_loc').split()[1])
                self.legT._set_loc(tmp_tup)

            if len(legend_handles) != 0:
                self.axes.add_artist(self.legT)

        if len(legend_handles)> 0:
            self.legDelta = self.axes.legend(legend_handles, legend_labels,
            framealpha = .05, fontsize = self.parent.MainParamDict['legendLabelSize'], loc = 'upper right')
            self.legDelta.get_frame().set_facecolor('k')
            self.legDelta.get_frame().set_linewidth(0.0)
            self.legDelta.set_draggable(True, update='loc')
            if self.GetPlotParam('PL_legend_loc') != 'N/A':
                tmp_tup = float(self.GetPlotParam('PL_legend_loc').split()[0]),float(self.GetPlotParam('PL_legend_loc').split()[1])
                self.legDelta._set_loc(tmp_tup)


    def OpenSettings(self):
        if self.settings_window is None:
            self.settings_window = SpectraSettings(self)
        else:
            self.settings_window.destroy()
            self.settings_window = SpectraSettings(self)


class SpectraSettings(Tk.Toplevel):
    def __init__(self, parent):
        self.parent = parent
        Tk.Toplevel.__init__(self)

        self.wm_title('Spectrum (%d,%d) Settings' % self.parent.FigWrap.pos)
        nb = ttk.Notebook(self) # This allows to make our subplot settings tabbed.

        frm = ttk.Frame(nb) # frm is the Spectral Chart settings
        frm2 = ttk.Frame(nb) # frm2 holds the measurement info
        nb.add(frm, text = 'Settings')
        nb.add(frm2, text = 'Measurements')
        nb.pack(fill=Tk.BOTH, expand = True)

        self.protocol('WM_DELETE_WINDOW', self.OnClosing)
        #Create some sizers

        self.bind('<Return>', self.TxtEnter)

        #####
        #
        # FIRST INITIALIZE THE STUFF FOR THE CHART SETTINGS!!!
        #
        #####

        # Create the OptionMenu to chooses the Chart Type:
        self.ctypevar = Tk.StringVar(self)
        self.ctypevar.set(self.parent.chartType) # default value
        self.ctypevar.trace('w', self.ctypeChanged)

        ttk.Label(frm, text="Choose Chart Type:").grid(row=0, column = 0)
        cmapChooser = ttk.OptionMenu(frm, self.ctypevar, self.parent.chartType, *tuple(self.parent.ChartTypes))
        cmapChooser.grid(row =0, column = 1, sticky = Tk.W + Tk.E)


        # Where the spectra come from: the saved spectra or the particles
        ttk.Label(frm, text='Spectra from:').grid(row = 1, column = 0, sticky = Tk.W)
        source = ttk.Frame(frm)
        source.grid(row = 1, column = 1, columnspan = 2, sticky = Tk.W)
        self.SourceVar = Tk.IntVar()
        self.SourceVar.set(int(self.parent.from_particles()))
        self.FileSourceButton = ttk.Radiobutton(source, text = 'saved spectra', variable = self.SourceVar,
                                                value = 0, command = self.SourceChanged)
        self.FileSourceButton.pack(side = Tk.LEFT, padx = (0, 8))
        ttk.Radiobutton(source, text = 'particles', variable = self.SourceVar,
                        value = 1, command = self.SourceChanged).pack(side = Tk.LEFT)

        # The quantity the spectrum is taken of
        ttk.Label(frm, text='Spectrum of:').grid(row = 2, column = 0, sticky = Tk.W)
        self.QuantityVar = Tk.StringVar(self, prtl_spectra.DISPLAY_NAMES[self.parent.quantity()])
        self.QuantityChooser = ttk.Combobox(frm, textvariable = self.QuantityVar,
                                            values = self.QuantityChoices(), state = 'readonly', width = 14)
        self.QuantityChooser.grid(row = 2, column = 1, sticky = Tk.W)
        self.QuantityChooser.bind('<<ComboboxSelected>>', self.QuantityChanged)

        ttk.Label(frm, text='Bins:').grid(row = 3, column = 0, sticky = Tk.W)
        self.BinsVar = Tk.StringVar(self, str(self.parent.GetPlotParam('prtl_bins')))
        self.BinsEntry = ttk.Entry(frm, textvariable = self.BinsVar, width = 7)
        self.BinsEntry.grid(row = 3, column = 1, sticky = Tk.W)

        # Which particles are binned
        self.FilterVPVar = Tk.IntVar()
        self.FilterVPVar.set(self.parent.GetPlotParam('filter_by_viewport'))
        self.FilterVPButton = ttk.Checkbutton(frm, text = 'Only the particles in the zoomed 2D view',
                                              variable = self.FilterVPVar,
                                              command = lambda: self.parent.SetPlotParam('filter_by_viewport', self.FilterVPVar.get()))
        self.FilterVPButton.grid(row = 9, column = 0, columnspan = 6, sticky = Tk.W)
        self.SamplingLabel = ttk.Label(frm, foreground = 'gray30', wraplength = 420, justify = Tk.LEFT)
        self.SamplingLabel.grid(row = 10, column = 0, columnspan = 6, sticky = Tk.W)


        # show ions
        self.IonVar = Tk.IntVar()
        self.IonVar.set(self.parent.GetPlotParam('show_ions'))
        cb = ttk.Checkbutton(frm, text = "Show ions",
                        variable = self.IonVar,
                        command = self.IonVarHandler)
        cb.grid(row = 6, column = 0, sticky = Tk.W)

        # show electrons
        self.eVar = Tk.IntVar()
        self.eVar.set(self.parent.GetPlotParam('show_electrons'))
        cb = ttk.Checkbutton(frm, text = "Show electrons",
                        variable = self.eVar,
                        command = self.eVarHandler)
        cb.grid(row = 6, column = 1, sticky = Tk.W)

        # Normalize spectra
        self.NormalizeVar = Tk.IntVar()
        self.NormalizeVar.set(self.parent.GetPlotParam('normalize_spectra'))
        cb = ttk.Checkbutton(frm, text = "Normalize Spectra",
                        variable = self.NormalizeVar,
                        command = self.NormalizeVarHandler)
        cb.grid(row = 7, column = 1, sticky = Tk.W)

        # show in rest frame
        self.RestVar = Tk.IntVar()
        self.RestVar.set(self.parent.GetPlotParam('rest_frame'))
        self.RestButton = ttk.Checkbutton(frm, text = "Show in rest frame",
                        variable = self.RestVar,
                        command = lambda:
                        self.parent.SetPlotParam('rest_frame', self.RestVar.get()))
        self.RestButton.grid(row = 7, column = 0, sticky = Tk.W)

        # show in rest frame
        self.BoostVar = Tk.IntVar()
        self.BoostVar.set(self.parent.GetPlotParam('BoostedIons'))
        cb = ttk.Checkbutton(frm, text = "Show ions spect shifted by mi/me",
                        variable = self.BoostVar,
                        command =self.BoostHandler)
        cb.grid(row = 8, column = 0, sticky = Tk.W)

        self.xLimVar = Tk.IntVar()
        self.xLimVar.set(self.parent.GetPlotParam('set_xlim'))
        self.xLimVar.trace('w', self.xLimChanged)



        self.xmin = Tk.StringVar()
        self.xmin.set(str(self.parent.GetPlotParam('x_min')))
        self.xmax = Tk.StringVar()
        self.xmax.set(str(self.parent.GetPlotParam('x_max')))


        cb = ttk.Checkbutton(frm, text ='Set xlim',
                        variable = self.xLimVar)
        cb.grid(row = 4, column =3,sticky = Tk.W)
#        ttk.Label(frm, text = 'Set xlim').grid(row = 4, column = 3, sticky = Tk.W)
        self.eLEnter = ttk.Entry(frm, textvariable=self.xmin, width=7)
        self.eLEnter.grid(row = 4, column =4)
        self.eREnter = ttk.Entry(frm, textvariable=self.xmax, width=7)
        self.eREnter.grid(row = 4, column =5)


        self.yLimVar = Tk.IntVar()
        self.yLimVar.set(self.parent.GetPlotParam('set_ylim'))
        self.yLimVar.trace('w', self.yLimChanged)



        self.ymin = Tk.StringVar()
        self.ymin.set(str(self.parent.GetPlotParam('y_min')))
        self.ymax = Tk.StringVar()
        self.ymax.set(str(self.parent.GetPlotParam('y_max')))


        cb = ttk.Checkbutton(frm, text ='Set log(y) lim',
                        variable = self.yLimVar)
        cb.grid(row = 5,  column =3, sticky = Tk.W)
#        ttk.Label(frm, text = 'Set log(y) lim').grid(row = 5, column =3, sticky = Tk.W)
        self.eLEnter = ttk.Entry(frm, textvariable=self.ymin, width=7)
        self.eLEnter.grid(row = 5, column =4)
        self.eREnter = ttk.Entry(frm, textvariable=self.ymax, width=7)
        self.eREnter.grid(row = 5, column =5)

        #####
        #
        # NOW WE INITALIZE STUFF FOR THE MEASUREMENTS
        #
        #####

        # Make an entry to change the integration region
        # A StringVar for a box to type in a value for the left ion region
        self.ileft = Tk.StringVar()
        # set it to the left value
        self.ileft.set(str(self.parent.GetPlotParam('IonLeft')))

        # A StringVar for a box to type in a value for the right ion region
        self.iright = Tk.StringVar()
        # set it to the right value
        self.iright.set(str(self.parent.GetPlotParam('IonRight')))

        # Now the electrons
        self.eleft = Tk.StringVar()
        self.eleft.set(str(self.parent.GetPlotParam('ElectronLeft')))
        self.eright = Tk.StringVar()
        self.eright.set(str(self.parent.GetPlotParam('ElectronRight')))

        ttk.Label(frm2, text='Energy Int region:').grid(row = 0, sticky = Tk.W)
        ttk.Label(frm2, text='left').grid(row = 0, column = 1, sticky = Tk.N)
        ttk.Label(frm2, text='right').grid(row = 0, column = 2, sticky = Tk.N)

        # the ion row
        ttk.Label(frm2, text='ions').grid(row= 1, sticky = Tk.N)
        # Make an button to change the wait time

        self.iLEnter = ttk.Entry(frm2, textvariable=self.ileft, width=7)
        self.iLEnter.grid(row =1, column = 1, sticky = Tk.W + Tk.E)

        self.iREnter = ttk.Entry(frm2, textvariable=self.iright, width=7)
        self.iREnter.grid(row = 1, column =2, sticky = Tk.W + Tk.E)

        ttk.Label(frm2, text='electrons').grid(row= 2, sticky = Tk.N)
        self.eLEnter = ttk.Entry(frm2, textvariable=self.eleft, width=7)
        self.eLEnter.grid(row = 2, column =1, sticky = Tk.W + Tk.E)
        self.eREnter = ttk.Entry(frm2, textvariable=self.eright, width=7)
        self.eREnter.grid(row = 2, column =2, sticky = Tk.W + Tk.E)

        self.RelVar = Tk.IntVar()
        self.RelVar.set(self.parent.GetPlotParam('PrtlIntegrationRelative'))
        self.RelVar.trace('w', self.RelChanged)
        cb = ttk.Checkbutton(frm2, text = "Energy Region relative to shock?",
                        variable = self.RelVar)
        cb.grid(row = 3, columnspan = 3, sticky = Tk.W)

        self.SetTeVar = Tk.IntVar()
        self.SetTeVar.set(self.parent.GetPlotParam('SetTe'))
        self.SetTeVar.trace('w', self.SetTeChanged)
        cb = ttk.Checkbutton(frm2, text='Show T_e', variable =  self.SetTeVar)
        cb.grid(row = 5, sticky = Tk.W)

        ttk.Label(frm2, text=u'\u0394'+u'\u0263' + ' =').grid(row= 5, column =1, sticky = Tk.N)

        self.SetTpVar = Tk.IntVar()
        self.SetTpVar.set(self.parent.GetPlotParam('SetTi'))
        self.SetTpVar.trace('w', self.SetTpChanged)

        cb = ttk.Checkbutton(frm2, text='Show T_i', variable =  self.SetTpVar)
        cb.grid(row = 6, sticky = Tk.W)
        ttk.Label(frm2, text=u'\u0394'+u'\u0263' + ' =').grid(row= 6, column =1, sticky = Tk.N)

        self.delgameVar = Tk.StringVar()
        self.delgameVar.set(str(self.parent.GetPlotParam('DelGame')))
        self.delgampVar = Tk.StringVar()
        self.delgampVar.set(str(self.parent.GetPlotParam('DelGami')))


        ttk.Entry(frm2, textvariable=self.delgameVar, width = 7).grid(row = 5, column = 2, sticky = Tk.N)
        ttk.Entry(frm2, textvariable=self.delgampVar, width = 7).grid(row = 6, column =2, sticky = Tk.N)

        #####
        #
        # ADD NORMALIZERS
        #
        #####

        self.eTempNormVar = Tk.StringVar()
        self.eTempNormVar.set(self.parent.GetPlotParam('eNormalizer'))
        labele = ttk.Label(frm2, text='log10(Norm)')#
        labele.grid(row = 5, column = 3)#, expand=0)


        # A slider that will select the 2D slice in the simulation


        self.txtEnterTe = ttk.Entry(frm2, textvariable=self.eTempNormVar, width=6)
        self.txtEnterTe.grid(row = 5, column = 4)
        self.sliderTe = ttk.Scale(frm2, from_=-6, to=6, command = self.TeScaleHandler)
        self.sliderTe.set(self.eTempNormVar.get())
        self.sliderTe.grid(row = 5, column = 5)#, expand=1)

        self.iTempNormVar = Tk.StringVar()
        self.iTempNormVar.set(self.parent.GetPlotParam('iNormalizer'))
        labeli = ttk.Label(frm2, text='log10(Norm)')#
        labeli.grid(row = 6, column = 3)#, expand=0)


        # A slider that will select the 2D slice in the simulation


        self.txtEnterTi = ttk.Entry(frm2, textvariable=self.iTempNormVar, width=6)
        self.txtEnterTi.grid(row = 6, column = 4)
        self.sliderTi = ttk.Scale(frm2, from_=-6, to=6, command = self.TiScaleHandler)
        self.sliderTi.set(self.iTempNormVar.get())
        self.sliderTi.grid(row = 6, column = 5)#, expand=1)

        # bind releasing the moust button to updating the plots.
        #self.slidery.bind("<ButtonRelease-1>", self.yUpdateValue)

        ttk.Label(frm2, text='Powerlaw fits:').grid(row = 8, sticky = Tk.W)
        ttk.Label(frm2, text='E_min [mc^2]').grid(row = 8, column = 1, sticky = Tk.N)
        ttk.Label(frm2, text='E_max [mc^2]').grid(row = 8, column = 2, sticky = Tk.N)

        self.PLFitEVar = Tk.IntVar()
        self.PLFitEVar.set(self.parent.GetPlotParam('DoPowerLawFitElectron'))
        self.PLFitEVar.trace('w', self.PLFitEChanged)
        ttk.Checkbutton(frm2, text='Electrons', variable =  self.PLFitEVar).grid(row = 9, sticky = Tk.W)

        self.E1Var = Tk.StringVar()
        self.E1Var.set(str(self.parent.GetPlotParam('PowerLawElectronMin')))
        self.E2Var = Tk.StringVar()
        self.E2Var.set(str(self.parent.GetPlotParam('PowerLawElectronMax')))


        ttk.Entry(frm2, textvariable=self.E1Var, width = 7).grid(row = 9, column = 1, sticky = Tk.N)
        ttk.Entry(frm2, textvariable=self.E2Var, width = 7).grid(row = 9, column =2, sticky = Tk.N)


        self.PLFitPVar = Tk.IntVar()
        self.PLFitPVar.set(self.parent.GetPlotParam('DoPowerLawFitIon'))
        self.PLFitPVar.trace('w', self.PLFitPChanged)
        ttk.Checkbutton(frm2, text='Ions', variable =  self.PLFitPVar).grid(row = 10, sticky = Tk.W)

        self.P1Var = Tk.StringVar()
        self.P1Var.set(str(self.parent.GetPlotParam('PowerLawIonMin')))
        self.P2Var = Tk.StringVar()
        self.P2Var.set(str(self.parent.GetPlotParam('PowerLawIonMax')))

        ttk.Entry(frm2, textvariable=self.P1Var, width = 7).grid(row = 10, column = 1, sticky = Tk.N)
        ttk.Entry(frm2, textvariable=self.P2Var, width = 7).grid(row = 10, column =2, sticky = Tk.N)


        ttk.Label(frm2, text='Measure eps:').grid(row = 11, column = 0, sticky = Tk.W)
        ttk.Label(frm2, text='E_inj [mc^2]').grid(row = 11, column = 1, sticky = Tk.N)
        ttk.Label(frm2, text='eps').grid(row = 11, column = 2, sticky = Tk.N)

        self.eps_p_fitVar = Tk.IntVar()
        self.eps_p_fitVar.set(self.parent.GetPlotParam('MeasureEpsP'))
        self.eps_p_fitVar.trace('w', self.eps_pFitChanged)
        ttk.Checkbutton(frm2, text='protons', variable =  self.eps_p_fitVar).grid(row = 12, sticky = Tk.W)

        self.EinjPVar = Tk.StringVar()
        self.EinjPVar.set(str(self.parent.GetPlotParam('GammaIonInjection')))
        ttk.Entry(frm2, textvariable=self.EinjPVar, width = 7).grid(row = 12, column = 1, sticky = Tk.N)
        ttk.Entry(frm2, textvariable=self.parent.eps_pVar, width = 7, state = 'readonly').grid(row = 12, column =2, sticky = Tk.N)

        self.eps_e_fitVar = Tk.IntVar()
        self.eps_e_fitVar.set(self.parent.GetPlotParam('MeasureEpsE'))
        self.eps_e_fitVar.trace('w', self.eps_eFitChanged)
        ttk.Checkbutton(frm2, text='electrons', variable =  self.eps_e_fitVar).grid(row = 13, sticky = Tk.W)

        self.EinjEVar = Tk.StringVar()
        self.EinjEVar.set(str(self.parent.GetPlotParam('GammaElectronInjection')))
        ttk.Entry(frm2, textvariable=self.EinjEVar, width = 7).grid(row = 13, column = 1, sticky = Tk.N)
        ttk.Entry(frm2, textvariable=self.parent.eps_eVar, width = 7, state = 'readonly').grid(row = 13, column =2, sticky = Tk.N)

        self.UpdateSourceControls()

    def TeScaleHandler(self, e):
        # if changing the scale will change the value of the parameter, do so
        if np.abs(float(self.eTempNormVar.get()) - self.sliderTe.get()) > 1E-4:
            self.eTempNormVar.set(self.sliderTe.get())
            self.parent.SetPlotParam('eNormalizer', self.sliderTe.get(), update_plot= False)
            self.parent.refresh()
            self.parent.parent.canvas.draw_idle()
    def BoostHandler(self):
        # if changing the scale will change the value of the parameter, do so
        if self.BoostVar.get() != self.parent.GetPlotParam('BoostedIons'):
            self.parent.boostedIonSpect[0].set_visible(self.BoostVar.get())
            self.parent.SetPlotParam('BoostedIons', self.BoostVar.get(), update_plot= False)
            self.parent.refresh()
            self.parent.parent.canvas.draw_idle()

    def TiScaleHandler(self, e):
        # if changing the scale will change the value of the parameter, do so
        if np.abs(float(self.iTempNormVar.get()) - self.sliderTi.get()) > 1E-4:
            self.iTempNormVar.set(self.sliderTi.get())
            self.parent.SetPlotParam('iNormalizer', self.sliderTi.get(), update_plot= False)
            self.parent.refresh()
            self.parent.parent.canvas.draw_idle()

    def ctypeChanged(self, *args):
        if self.ctypevar.get() == self.parent.chartType:
            pass
        else:
            self.parent.ChangePlotType(self.ctypevar.get())
            self.destroy()
    def IonVarHandler(self, *args):
        if self.IonVar.get() == self.parent.GetPlotParam('show_ions'):
            pass
        else:
            self.parent.ion_spect[0].set_visible(self.IonVar.get())
            # I could do a better job here...
            self.parent.SetPlotParam('show_ions', self.IonVar.get(), NeedsRedraw = True)

    def eVarHandler(self, *args):
        if self.eVar.get() == self.parent.GetPlotParam('show_electrons'):
            pass
        else:
            self.parent.electron_spect[0].set_visible(self.eVar.get())
            self.parent.SetPlotParam('show_electrons', self.eVar.get(), NeedsRedraw = True)


    def NormalizeVarHandler(self, *args):
        if self.NormalizeVar.get() == self.parent.GetPlotParam('normalize_spectra'):
            pass
        else:
            self.parent.SetPlotParam('normalize_spectra', self.NormalizeVar.get())

    def QuantityChoices(self):
        '''The names of the quantities a spectrum can be taken of from the
        current source; the saved spectra only hold momentum and energy.'''
        quantities = prtl_spectra.QUANTITIES if self.parent.from_particles() else prtl_spectra.FILE_QUANTITIES
        return [prtl_spectra.DISPLAY_NAMES[q] for q in quantities]

    def UpdateSourceControls(self):
        '''Enable the controls that apply to the current source.'''
        from_particles = self.parent.from_particles()
        self.SourceVar.set(int(from_particles))
        self.FileSourceButton.config(state = Tk.NORMAL if self.parent.has_spectra_file() else Tk.DISABLED)
        self.QuantityChooser.config(values = self.QuantityChoices())
        self.QuantityVar.set(prtl_spectra.DISPLAY_NAMES[self.parent.quantity()])
        particles_only = Tk.NORMAL if from_particles else Tk.DISABLED
        self.BinsEntry.config(state = particles_only)
        self.FilterVPButton.config(state = particles_only)
        # The rest-frame spectra are ones Tristan saved.
        self.RestButton.config(state = Tk.DISABLED if from_particles else Tk.NORMAL)
        self.UpdateSampling()

    def UpdateSampling(self):
        '''Say where the spectra come from.'''
        try:
            self.SamplingLabel.config(text = self.parent.sampling_description())
        except Tk.TclError:
            # The window is already gone.
            pass

    def SourceChanged(self):
        if self.SourceVar.get() == int(self.parent.from_particles()):
            return
        old = self.parent.quantity()
        self.parent.SetPlotParam('spect_source', self.SourceVar.get(), update_plot = False)
        # The saved spectra only hold momentum and energy, so the quantity
        # may have changed with the source.
        if self.parent.quantity() != old:
            self.SetLimitsFor(self.parent.quantity())
        # Phase plots mark the x range of the saved spectra only.
        self.parent.SetPlotParam('spect_source', self.SourceVar.get(), NeedsRedraw = True)
        self.UpdateSourceControls()

    def QuantityChanged(self, *args):
        by_name = {name: q for q, name in prtl_spectra.DISPLAY_NAMES.items()}
        quantity = by_name[self.QuantityVar.get()]
        if quantity == self.parent.quantity():
            return
        self.parent.SetPlotParam('spect_quantity', quantity, update_plot = False)
        if quantity in prtl_spectra.FILE_QUANTITIES:
            self.parent.SetPlotParam('spectral_type', prtl_spectra.FILE_QUANTITIES.index(quantity), update_plot = False)
        self.SetLimitsFor(quantity)
        self.parent.SetPlotParam('spect_quantity', quantity, NeedsRedraw = True)
        self.UpdateSampling()

    def SetLimitsFor(self, quantity):
        '''Limits that suit `quantity`: the usual ones for momentum and energy,
        and fitted to the spectrum for the others, whose ranges vary.'''
        defaults = {'momentum': (0.05, 200), 'energy': (0.0005, 100)}
        if quantity in defaults:
            self.parent.SetPlotParam('x_min', defaults[quantity][0], update_plot = False)
            self.parent.SetPlotParam('x_max', defaults[quantity][1], update_plot = False)
            self.parent.SetPlotParam('set_xlim', True, update_plot = False)
            self.parent.SetPlotParam('set_ylim', True, update_plot = False)
        else:
            self.parent.SetPlotParam('set_xlim', False, update_plot = False)
            self.parent.SetPlotParam('set_ylim', False, update_plot = False)
        # The traces compare with the params, so these do not renew the plot.
        self.xmin.set(str(self.parent.GetPlotParam('x_min')))
        self.xmax.set(str(self.parent.GetPlotParam('x_max')))
        self.xLimVar.set(self.parent.GetPlotParam('set_xlim'))
        self.yLimVar.set(self.parent.GetPlotParam('set_ylim'))

    def BinsCallback(self):
        try:
            bins = int(float(self.BinsVar.get()))
        except ValueError:
            bins = 0
        if bins < 1:
            self.BinsVar.set(str(self.parent.GetPlotParam('prtl_bins')))
            return False
        self.BinsVar.set(str(bins))
        if bins == self.parent.GetPlotParam('prtl_bins'):
            return False
        self.parent.SetPlotParam('prtl_bins', bins, update_plot = False)
        return self.parent.from_particles()

    def TxtEnter(self, e):
        to_reload = False
        to_reload += self.FieldsCallback()
        to_reload += self.MeasuresCallback()
        to_reload += self.BinsCallback()
        if to_reload:
            self.parent.SetPlotParam('x_min', self.parent.GetPlotParam('x_min'))
    def eps_pFitChanged(self, *args):
        if self.eps_p_fitVar.get() == self.parent.GetPlotParam('MeasureEpsP'):
            pass
        else:
            self.parent.SetPlotParam('MeasureEpsP',self.eps_p_fitVar.get())

    def eps_eFitChanged(self, *args):
        if self.eps_e_fitVar.get() == self.parent.GetPlotParam('MeasureEpsE'):
            pass
        else:
            self.parent.SetPlotParam('MeasureEpsE', self.eps_e_fitVar.get())


    def PLFitEChanged(self, *args):
        if self.PLFitEVar.get() == self.parent.GetPlotParam('DoPowerLawFitElectron'):
            pass
        else:
            self.parent.SetPlotParam('DoPowerLawFitElectron', self.PLFitEVar.get())

    def PLFitPChanged(self, *args):
        if self.PLFitPVar.get() == self.parent.GetPlotParam('DoPowerLawFitIon'):
            pass
        else:
            self.parent.SetPlotParam('DoPowerLawFitIon', self.PLFitPVar.get())

    def CheckIfTeChanged(self):
        to_reload = False
        try:
            # make sure the user types in a float
            if np.abs(float(self.delgameVar.get()) - self.parent.GetPlotParam('DelGame')) > 1E-12:
                self.parent.SetPlotParam('DelGame', float(self.delgameVar.get()), update_plot = False)
                self.parent.refresh()
                self.parent.parent.canvas.draw_idle()

        except ValueError:
            #if they type in random stuff, just set it ot the param value
            self.delgameVar.set(str(self.parent.GetPlotParam('DelGame')))
        return to_reload

    def CheckIfTpChanged(self):
        to_reload = False
        try:
            # make sure the user types in a float
            if np.abs(float(self.delgampVar.get()) - self.parent.GetPlotParam('DelGami')) > 1E-12:
                self.parent.SetPlotParam('DelGami', float(self.delgampVar.get()), update_plot=False)
                self.parent.refresh()
                self.parent.parent.canvas.draw_idle()



        except ValueError:
            #if they type in random stuff, just set it ot the param value
            self.delgampVar.set(str(self.parent.GetPlotParam('DelGami')))
        return to_reload

    def CheckIfEpsChanged(self):
        to_reload = False

        # The protons first
        try:
            # First check if the injection energy changed
            if np.abs(float(self.EinjPVar.get()) -self.parent.GetPlotParam('GammaIonInjection'))>1E-8:
                # Set the parent value to the var value
                self.parent.SetPlotParam('GammaIonInjection', float(self.EinjPVar.get()), update_plot = False )
                to_reload += self.parent.GetPlotParam('MeasureEpsP')
        except ValueError:
            #if they type in random stuff, just set it to the value
            self.EinjPVar.set(str(self.parent.GetPlotParam('GammaIonInjection')))

        # Now the electrons
        try:
            # First check if the injection energy changed
            if np.abs(float(self.EinjEVar.get()) -self.parent.GetPlotParam('GammaElectronInjection'))>1E-8:
                # Set the parent value to the var value
                self.parent.SetPlotParam('GammaElectronInjection', float(self.EinjEVar.get()), update_plot = False)
                to_reload += self.parent.GetPlotParam('MeasureEpsE')
        except ValueError:
            #if they type in random stuff, just set it to the value
            self.EinjEVar.set(str(self.parent.GetPlotParam('GammaElectronInjection')))


        return to_reload

    def CheckIfPLChanged(self):
        to_reload = False
        VarList = [[self.E1Var, self.E2Var], [self.P1Var, self.P2Var]]
        KeyList = [['PowerLawElectronMin', 'PowerLawElectronMax'], ['PowerLawIonMin', 'PowerLawIonMax']]
        PLList = ['DoPowerLawFitElectron', 'DoPowerLawFitIon']

        for j in range(2):
            try:
                # First check if the left index changed
                if np.abs(float(VarList[j][0].get())- self.parent.GetPlotParam(KeyList[j][0]))>1E-8:
                    # See if the left index is larger than the right index
                    if float(VarList[j][0].get()) > float(VarList[j][1].get()):
                        # it is, so make it larger:
                        VarList[j][1].set(str(float(VarList[j][0].get())*2))
                        #set the parent value to the right var value
                        self.parent.SetPlotParam(KeyList[j][1], float(VarList[j][1].get()), update_plot = False)

                    # Set the parent value to the left var value
                    self.parent.SetPlotParam(KeyList[j][0], float(VarList[j][0].get()), update_plot = False)
                    to_reload += self.parent.GetPlotParam(PLList[j])
            except ValueError:
                #if they type in random stuff, just set it to the value
                VarList[j][0].set(str(self.parent.GetPlotParam(KeyList[j][0])))

            try:
                # Now see if the right index changed
                if np.abs(float(VarList[j][1].get())- self.parent.GetPlotParam(KeyList[j][1]))>1E-8:
                    # See if the left index is smaller than the right index
                    if float(VarList[j][1].get()) < float(VarList[j][0].get()):
                        # it is, so make it smaller:
                        VarList[j][0].set(str(float(VarList[j][1].get())*.5))
                        #set the parent value to the left var value
                        self.parent.SetPlotParam(KeyList[j][0], float(VarList[j][0].get()), update_plot = False)

                    # Set the parent value to the right var value
                    self.parent.SetPlotParam(KeyList[j][1], float(VarList[j][1].get()), update_plot = False)
                    to_reload += self.parent.GetPlotParam(PLList[j])

            except ValueError:
                #if they type in random stuff, just set it to the value
                VarList[j][1].set(str(self.parent.GetPlotParam(KeyList[j][1])))
        return to_reload

    def CheckIfFloatChanged(self, tkVar, paramKey):
        to_reload = False
        try:
            #make sure the user types in a float
            if np.abs(float(tkVar.get() ) - self.parent.GetPlotParam(paramKey)) >1E-8:
                self.parent.SetPlotParam(paramKey, float(tkVar.get()), update_plot = False)
                to_reload = True
            return to_reload

        except ValueError:
            #if they type in random stuff, just set it to the param value
            tkVar.set(str(self.parent.GetPlotParam(paramKey)))
            return to_reload

    def SetTeChanged(self, *args):
        if self.SetTeVar.get()==self.parent.GetPlotParam('SetTe'):
            pass
        else:
            self.parent.SetPlotParam('SetTe', self.SetTeVar.get())

    def SetTpChanged(self, *args):
        if self.SetTpVar.get()==self.parent.GetPlotParam('SetTi'):
            pass
        else:
            self.parent.SetPlotParam('SetTi', self.SetTpVar.get())


    def RelChanged(self, *args):
        if self.RelVar.get()==self.parent.GetPlotParam('PrtlIntegrationRelative'):
            pass
        else:
            self.parent.SetPlotParam('PrtlIntegrationRelative', self.RelVar.get())


    def CheckIfNormsChanged(self):
        to_reload = False
        if np.abs(float(self.eTempNormVar.get()) - self.parent.GetPlotParam('eNormalizer'))>1E-8:
            self.parent.SetPlotParam('eNormalizer', float(self.eTempNormVar.get()), update_plot = False)
            self.sliderTe.set(float(self.eTempNormVar.get()))
            to_reload += self.parent.GetPlotParam('SetTe')
        if np.abs(float(self.iTempNormVar.get()) - self.parent.GetPlotParam('iNormalizer'))>1E-8:
            self.parent.SetPlotParam('iNormalizer', float(self.iTempNormVar.get()), update_plot = False)
            self.sliderTi.set(float(self.iTempNormVar.get()))
            to_reload += self.parent.GetPlotParam('SetTi')
        return to_reload

    def MeasuresCallback(self):
        tkvarIntList = [self.ileft, self.iright, self.eleft, self.eright]
        IntValList = ['IonLeft', 'IonRight', 'ElectronLeft', 'ElectronRight']

        to_reload = False



        for j in range(len(tkvarIntList)):
            to_reload += self.CheckIfFloatChanged(tkvarIntList[j], IntValList[j])

        to_reload += self.CheckIfTeChanged()
        to_reload += self.CheckIfTpChanged()
        to_reload += self.CheckIfNormsChanged()
        to_reload += self.CheckIfPLChanged()
        to_reload += self.CheckIfEpsChanged()

        return to_reload

    def FieldsCallback(self):
        tkvarLimList = [self.xmin, self.xmax, self.ymin, self.ymax]
        plot_param_List = ['x_min', 'x_max', 'y_min', 'y_max']
        tkvarSetList = [self.xLimVar, self.xLimVar, self.yLimVar, self.yLimVar]
        to_reload = False
        for j in range(len(tkvarLimList)):
            try:
            #make sure the user types in a int
                if np.abs(float(tkvarLimList[j].get()) - self.parent.GetPlotParam(plot_param_List[j])) > 1E-8:
                    self.parent.SetPlotParam(plot_param_List[j], float(tkvarLimList[j].get()), update_plot = False)
                    to_reload += True*tkvarSetList[j].get()

            except ValueError:
                #if they type in random stuff, just set it ot the param value
                tkvarLimList[j].set(str(self.parent.GetPlotParam(plot_param_List[j])))
        return to_reload


    def xLimChanged(self, *args):
        if self.xLimVar.get() == self.parent.GetPlotParam('set_xlim'):
            pass
        else:
            self.parent.SetPlotParam('set_xlim', self.xLimVar.get())

    def yLimChanged(self, *args):
        if self.yLimVar.get() == self.parent.GetPlotParam('set_ylim'):
            pass
        else:
            self.parent.SetPlotParam('set_ylim', self.yLimVar.get())

    def OnClosing(self):
        self.parent.settings_window = None
        self.destroy()
