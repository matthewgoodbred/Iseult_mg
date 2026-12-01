#!/usr/bin/env pythonw
import qt_compat as Tk
from qt_compat import ttk
import matplotlib
import theme
import numpy as np
import numpy.ma as ma
import new_cmaps
from new_cnorms import PowerNormWithNeg, PowerNormFunc
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as PathEffects
from matplotlib.ticker import FuncFormatter
import streamlines
import vector_arrows
import plot_axes
import settings_layout as layout
import data_loading

class DensPanel:
    # A dictionary of all of the parameters for this plot with the default parameters

    plot_param_dict = {'twoD': 0,
                       'dens_type': 0, #0 = n, 1 = n_i, 2 =n_e, 3=rho, 4=divE, 5=one species
                       'dens_species': 1, # Tristan v2 species shown when dens_type is 5
                       'show_cbar': True,
                       'set_color_limits': False,
                       'v_min': 0,
                       'v_max' : 10,
                       'set_v_min': False,
                       'set_v_max': False,
                       'show_labels' : True,
                       'show_shock' : False,
                       'OutlineText': True,
                       'spatial_x': True,
                       'spatial_y': False,
                       'interpolation': 'none',
                       'normalize_density': True, # Normalize density to it's upstream values
                       'cnorm_type': 'Linear', # Colormap norm;  options are Pow or Linear
                       'cpow_num': 0.6, # Used in the PowerNorm
                       'UseDivCmap': False,
                       'div_midpoint': 0.0,
                       'stretch_colors': False,
                       'cmap': 'None', # If cmap is none, the plot will inherit the parent's cmap
                       'show_cpu_domains': False, # plots lines showing how the CPUs are divvying up the computational region
                       'face_color': 'gainsboro'}

    streamlines.add_streamline_params(plot_param_dict)
    vector_arrows.add_vector_params(plot_param_dict)
    plot_axes.add_axis_params(plot_param_dict)

    gradient =  np.linspace(0, 1, 256)# A way to make the colorbar display better
    gradient = np.vstack((gradient, gradient))

    def __init__(self, parent, figwrapper):
        self.settings_window = None
        self.FigWrap = figwrapper
        self.parent = parent
        self.ChartTypes = self.FigWrap.PlotTypeDict.keys()
        self.chartType = self.FigWrap.chartType
        self.figure = self.FigWrap.figure
        self.SetPlotParam('spatial_y', self.GetPlotParam('twoD'), update_plot = False)
        self.InterpolationMethods = ['none','nearest', 'bilinear', 'bicubic', 'spline16',
            'spline36', 'hanning', 'hamming', 'hermite', 'kaiser', 'quadric',
            'catrom', 'gaussian', 'bessel', 'mitchell', 'sinc', 'lanczos']

    def norm(self, vmin=None, vmax=None):
        if self.GetPlotParam('cnorm_type') =="Linear":
            if self.GetPlotParam('UseDivCmap'):
                return PowerNormWithNeg(1.0, vmin, vmax, midpoint = self.GetPlotParam('div_midpoint'), stretch_colors = self.GetPlotParam('stretch_colors'))
            else:
                return mcolors.Normalize(vmin, vmax)
        elif self.GetPlotParam('cnorm_type') == "Log":
            return  mcolors.LogNorm(vmin, vmax)
        else:
            return PowerNormWithNeg(self.GetPlotParam('cpow_num'), vmin, vmax, div_cmap = self.GetPlotParam('UseDivCmap'),midpoint = self.GetPlotParam('div_midpoint'), stretch_colors = self.GetPlotParam('stretch_colors'))

    def ChangePlotType(self, str_arg):
        self.FigWrap.ChangeGraph(str_arg)

    def set_plot_keys(self):
        '''A helper function that will insure that each hdf5 file will only be
        opened once per time step'''
        # First make sure that omega_plasma & xi is loaded so we can fix the
        # x & y distances.

        self.arrs_needed = ['c_omp', 'istep', 'dens']

        # Load ppc if we are normalizing the density
        self.arrs_needed.append('ppc0')
        # To plot rho we need both dens and densi
        if self.GetPlotParam('dens_type') > 0 and self.GetPlotParam('dens_type') != 4: # Load the ion density
            self.arrs_needed.append('densi')

        if self.GetPlotParam('dens_type') == 4:
            self.arrs_needed.append('divE')

        if self.GetPlotParam('dens_type') == 5:
            self.arrs_needed.append('dens_sp%d' % self.GetPlotParam('dens_species'))

        if (self.GetPlotParam('show_streamlines') or self.GetPlotParam('show_az_contours')) and self.GetPlotParam('twoD'):
            streamlines.add_streamline_plot_keys(self)

        if self.GetPlotParam('show_vectors') and self.GetPlotParam('twoD'):
            vector_arrows.add_vector_plot_keys(self)

        return self.arrs_needed
    def LoadData(self):
        ''' A Helper function that loads the data for the plot'''
        if self.GetPlotParam('cmap') == 'None':
            if self.GetPlotParam('UseDivCmap'):
                self.cmap = self.parent.MainParamDict['DivColorMap']
            else:
                self.cmap = self.parent.MainParamDict['ColorMap']

        else:
            self.cmap = self.GetPlotParam('cmap')


        if self.GetPlotParam('normalize_density'):
            self.ppc0 = self.FigWrap.LoadKey('ppc0')
        elif not np.isnan(self.FigWrap.LoadKey('ppc0')):
            self.ppc0 = 1.0
        else:
            self.SetPlotParam('normalize_density', False, update_plot = False)

        self.dens_color = new_cmaps.cmaps[self.parent.MainParamDict['ColorMap']](0.5)
        # get c_omp and istep to convert cells to physical units
        self.c_omp = self.FigWrap.LoadKey('c_omp')
        self.istep = self.FigWrap.LoadKey('istep')
        self.dens = self.FigWrap.LoadKey('dens')[:,:,:]

        # Now calculate rho if needed.
        if self.GetPlotParam('dens_type') == 1:
            if 'densi' in self.parent.DataDict.keys():
                self.densi = self.parent.DataDict['densi']
            else:
                self.densi = self.FigWrap.LoadKey('densi')[:,:,:]
                self.parent.DataDict['densi'] = self.densi
        if self.GetPlotParam('dens_type') == 2:
            if 'dense' in self.parent.DataDict.keys():
                self.dense = self.parent.DataDict['dense']
            else:
                self.dense = self.FigWrap.LoadKey('dens')[:,:,:]-self.FigWrap.LoadKey('densi')[:,:,:]
                self.parent.DataDict['dense'] = self.dense

        if self.GetPlotParam('dens_type')== 3: # rho
            if 'rho' in self.parent.DataDict.keys():
                self.rho = self.parent.DataDict['rho']
            else:
                self.rho = 2*self.FigWrap.LoadKey('densi')[:,:,:] - self.dens
                self.parent.DataDict['rho'] = self.rho

        if self.GetPlotParam('dens_type') == 4:
            if 'divE' in self.parent.DataDict.keys():
                self.divE = self.parent.DataDict['divE']
            else:
                self.divE = self.FigWrap.LoadKey('divE')
            if isinstance(self.divE, (float, int)) and np.isnan(self.divE):
                self.divE = np.full_like(self.dens, np.nan)

        if self.GetPlotParam('dens_type') == 5:
            self.dens_sp = self.FigWrap.LoadKey('dens_sp%d' % self.GetPlotParam('dens_species'))[:,:,:]

        if 'xaxis_values' in self.parent.DataDict.keys():
            # Generate the x and y axes
            self.xaxis_values = self.parent.DataDict['xaxis_values']
        else:
            self.xaxis_values = np.arange(self.dens.shape[2])/self.c_omp*self.istep
            self.parent.DataDict['xaxis_values'] = self.xaxis_values
        # y values not needed so commenting out
        # self.y_values =  np.arange(self.zval.shape[0])/self.c_omp*self.istep

    def dens_array(self):
        '''The array the panel is currently showing.'''
        names = {0: 'dens', 1: 'densi', 2: 'dense', 3: 'rho', 4: 'divE', 5: 'dens_sp'}
        return getattr(self, names.get(self.GetPlotParam('dens_type'), 'dens'))

    def dens_label(self, dens_type, normalized, two_d, species = None):
        '''The label for a density type: the 2D annotation, or the 1D y-axis label.'''
        if species is None:
            species = self.GetPlotParam('dens_species')
        symbols = {0: 'n', 1: 'n_i', 2: 'n_e', 3: r'\rho', 4: r'{\rm divE}', 5: 'n_{%d}' % species}
        symbol = symbols.get(dens_type, 'n')
        if two_d:
            return r'$%s/n_0$' % symbol if normalized else r'$%s$' % symbol
        if dens_type == 0:
            symbol = r'{\rm density}'
        return r'$%s\ [n_0]$' % symbol if normalized else r'$%s$' % symbol

    def line_data(self):
        '''The (axis values, data) pair for the 1D lineout.'''
        values, data = plot_axes.lineout_data(self, self.dens_array())
        if self.GetPlotParam('normalize_density'):
            data = data*self.ppc0**(-1)
        return values, data

    def draw(self):
        self.vector_cid_x = None
        self.vector_cid_y = None
        self.vector_quiver = None
        if self.GetPlotParam('OutlineText'):
            self.annotate_kwargs = {'horizontalalignment': 'right',
            'verticalalignment': 'top',
            'size' : self.parent.MainParamDict['annotateTextSize'],
            'path_effects' : [PathEffects.withStroke(linewidth=1.5,foreground="k")]
            }
        else:
            self.annotate_kwargs = {'horizontalalignment' : 'right',
            'verticalalignment' : 'top',
            'size' : self.parent.MainParamDict['annotateTextSize']}

        # Set the tick color
        tick_color = theme.fg()

        # Create a gridspec to handle spacing better
        self.gs = gridspec.GridSpecFromSubplotSpec(100,100, subplot_spec = self.parent.CellSpec(self.FigWrap.pos))#, bottom=0.2,left=0.1,right=0.95, top = 0.95)

        # Now that the data is loaded, start making the plots
        if self.GetPlotParam('twoD'):
            # Link up the spatial axes if desired
            # Only panels with the same physical coordinate on the same plot
            # axis can share limits, which MainApp works out for us.
            share_x_ax, share_y_ax = self.parent.GetSharedAxes(self.FigWrap.pos)
            self.axes = self.figure.add_subplot(self.gs[self.parent.axes_extent[0]:self.parent.axes_extent[1], self.parent.axes_extent[2]:self.parent.axes_extent[3]],
            sharex = share_x_ax,
            sharey = share_y_ax)

            # First choose the 'zval' to plot, we can only do one because it is 2-d.
            self.zval = self.dens_array()
            if self.FigWrap.GetPlotParam('normalize_density'):
                self.zval = self.zval*self.ppc0**(-1.0)
            self.two_d_label = self.dens_label(self.GetPlotParam('dens_type'), self.GetPlotParam('normalize_density'), True)


            self.cax = self.axes.imshow(plot_axes.two_d_slice(self, self.zval), norm = self.norm(), origin = 'lower',
                                        **plot_axes.image_kwargs(self))


            self.ymin = 0
            self.ymax =  self.cax.get_array().shape[0]/self.c_omp*self.istep
            self.xmin = 0
            self.xmax =  self.cax.get_array().shape[1]/self.c_omp*self.istep

            self.vmin = self.cax.get_array().min()
            if self.GetPlotParam('set_v_min'):
                self.vmin = self.GetPlotParam('v_min')
            self.vmax = self.cax.get_array().max()
            if self.GetPlotParam('set_v_max'):
                self.vmax = self.GetPlotParam('v_max')
            if self.GetPlotParam('UseDivCmap') and self.GetPlotParam('stretch_colors'):
                self.vmax = max(np.abs(self.vmin), self.vmax)
                self.vmin = -self.vmax
            self.cax.norm.vmin = self.vmin
            self.cax.norm.vmax = self.vmax
            self.cax.set_interpolation(self.GetPlotParam('interpolation'))
            self.cax.set_cmap(new_cmaps.cmaps[self.cmap])
            self.cax.set_extent([self.xmin, self.xmax, self.ymin, self.ymax])

            self.shockline_2d = plot_axes.add_marker_line(self, 'x', self.parent.shock_loc,
                                                    linewidth = 1.5,
                                                    linestyle = '--',
                                                    color = self.parent.shock_color,
                                                    path_effects=[PathEffects.Stroke(linewidth=2, foreground='k'),
                                                    PathEffects.Normal()])
            self.shockline_2d.set_visible(self.GetPlotParam('show_shock') and plot_axes.shows_axis(self, 'x'))

            self.an_2d = self.axes.annotate(self.two_d_label,
                                            xy = (0.9,.9),
                                            xycoords= 'axes fraction',
                                            color = 'white',
                                            **self.annotate_kwargs)
            self.an_2d.set_visible(self.GetPlotParam('show_labels'))


            self.axC = self.figure.add_subplot(self.gs[self.parent.cbar_extent[0]:self.parent.cbar_extent[1], self.parent.cbar_extent[2]:self.parent.cbar_extent[3]])
            self.parent.cbarList.append(self.axC)
            if self.parent.MainParamDict['HorizontalCbars']:
                self.cbar = self.axC.imshow(self.gradient, aspect='auto',
                                            cmap=new_cmaps.cmaps[self.cmap])
                # Make the colobar axis more like the real colorbar
                self.cbar.set_extent([0, 1.0, 0, 1.0])
                self.axC.tick_params(axis='x',
                                which = 'both', # bothe major and minor ticks
                                top = False, # turn off top ticks
                                labelsize=self.parent.MainParamDict['NumFontSize'])

                self.axC.tick_params(axis='y',          # changes apply to the y-axis
                                which='both',      # both major and minor ticks are affected
                                left=False,      # ticks along the bottom edge are off
                                right=False,         # ticks along the top edge are off
                                labelleft=False)
            else: #Cbar is on the vertical
                self.cbar = self.axC.imshow(np.transpose(self.gradient)[::-1], aspect='auto',
                                            cmap=new_cmaps.cmaps[self.cmap])
                # Make the colobar axis more like the real colorbar
                self.cbar.set_extent([0, 1.0, 0, 1.0])
                self.axC.tick_params(axis='x',
                                which = 'both', # bothe major and minor ticks
                                top = False, # turn off top ticks
                                bottom = False, # turn off top ticks
                                labelbottom = False, # turn off top ticks
                                labelsize=self.parent.MainParamDict['NumFontSize'])

                self.axC.tick_params(axis='y',          # changes apply to the y-axis
                                which='both',      # both major and minor ticks are affected
                                left=False,      # ticks along the bottom edge are off
                                right=True,         # ticks along the top edge are off
                                labelleft=False,
                                labelright = True,
                                labelsize = self.parent.MainParamDict['NumFontSize'])

            if not self.GetPlotParam('show_cbar'):
                self.axC.set_visible(False)
            else:
                self.CbarTickFormatter()

            if int(matplotlib.__version__[0]) < 2:
                self.axes.set_axis_bgcolor(self.GetPlotParam('face_color'))
            else:
                self.axes.set_facecolor(theme.axes_face(self.GetPlotParam('face_color')))

            self.axes.tick_params(labelsize = self.parent.MainParamDict['NumFontSize'], color=tick_color)

            plot_axes.apply_limits(self, (self.xmin, self.xmax), (self.ymin, self.ymax))
            horiz_axis, vert_axis = plot_axes.two_d_axes(self)
            self.axes.set_xlabel(plot_axes.AXIS_LABELS[horiz_axis], labelpad = self.parent.MainParamDict['xLabelPad'], color = theme.fg(), size = self.parent.MainParamDict['AxLabelSize'])
            self.axes.set_ylabel(plot_axes.AXIS_LABELS[vert_axis], labelpad = self.parent.MainParamDict['yLabelPad'], color = theme.fg(), size = self.parent.MainParamDict['AxLabelSize'])


        else:
            # Do the 1D Plots
            share_x_ax, share_y_ax = self.parent.GetSharedAxes(self.FigWrap.pos)
            self.axes = self.figure.add_subplot(self.gs[self.parent.axes_extent[0]:self.parent.axes_extent[1], self.parent.axes_extent[2]:self.parent.axes_extent[3]],
            sharex = share_x_ax)
            self.prof_axis = plot_axes.plot_axis_name(self)
            self.prof_values = plot_axes.profile_values(self)

            # Make the 1-D plots
            self.linedens = self.axes.plot(*self.line_data(), color = self.dens_color)

            #### Set the ylims... there is a problem where it scales the ylims for the invisible lines:
            min_max = [self.linedens[0].get_data()[1].min(), self.linedens[0].get_data()[1].max()]
            dist = min_max[1]-min_max[0]
            if dist == 0:
                # flat data (e.g. t=0): pad so the ylims are not singular
                dist = abs(min_max[0]) if min_max[0] != 0 else 1.0
            min_max[0] -= 0.04*dist
            min_max[1] += 0.04*dist
            if self.GetPlotParam('stretch_colors'):
                tmp = max(abs(min_max[0]), abs(min_max[1]))
                min_max = [-tmp, tmp]
            self.axes.set_ylim(min_max)
            self.shock_line = plot_axes.add_marker_line(self, 'x', self.parent.shock_loc, linewidth = 1.5, linestyle = '--', color = self.parent.shock_color, path_effects=[PathEffects.Stroke(linewidth=2, foreground='k'),
                    PathEffects.Normal()])
            self.shock_line.set_visible(self.GetPlotParam('show_shock') and plot_axes.shows_axis(self, 'x'))

            if int(matplotlib.__version__[0]) < 2:
                self.axes.set_axis_bgcolor(self.GetPlotParam('face_color'))
            else:
                self.axes.set_facecolor(theme.axes_face(self.GetPlotParam('face_color')))

            self.axes.tick_params(labelsize = self.parent.MainParamDict['NumFontSize'], color=tick_color)

            plot_axes.apply_limits(self)

            if self.GetPlotParam('set_v_min'):
                self.axes.set_ylim(bottom = self.GetPlotParam('v_min'))
            if self.GetPlotParam('set_v_max'):
                self.axes.set_ylim(top = self.GetPlotParam('v_max'))

            # Handle the axes labeling
            tmp_str = self.dens_label(self.GetPlotParam('dens_type'), self.GetPlotParam('normalize_density'), False)
            self.axes.set_xlabel(plot_axes.AXIS_LABELS[self.prof_axis], labelpad = self.parent.MainParamDict['xLabelPad'], color = theme.fg(), size = self.parent.MainParamDict['AxLabelSize'])
            self.axes.set_ylabel(tmp_str, labelpad = self.parent.MainParamDict['yLabelPad'], color = theme.fg(), size = self.parent.MainParamDict['AxLabelSize'])

        if self.GetPlotParam('show_streamlines') and self.GetPlotParam('twoD'):
            streamlines.draw_streamlines(self)

        if self.GetPlotParam('show_az_contours') and self.GetPlotParam('twoD'):
            streamlines.draw_az_contours(self)

        if self.GetPlotParam('show_vectors') and self.GetPlotParam('twoD'):
            if not (hasattr(self, '_in_refresh') and self._in_refresh):
                vector_arrows.draw_vectors(self)

        if self.GetPlotParam('show_cpu_domains'):
            self.FigWrap.SetCpuDomainLines()
        vector_arrows.register_zoom_callback(self)

    def refresh(self):
        '''This is a function that will be called only if self.axes already
        holds a density type plot. We only update things that have shown.  If
        hasn't changed, or isn't viewed, don't touch it. The difference between this and last
        time, is that we won't actually do any drawing in the plot. The plot
        will be redrawn after all subplots data is changed. '''

        # Main goal, only change what is showing..
        # First do the 1D plots, because it is simpler
        if self.GetPlotParam('twoD') == 0:
            self.prof_axis = plot_axes.plot_axis_name(self)
            self.prof_values = plot_axes.profile_values(self)
            self.linedens[0].set_data(*self.line_data())

            #### Set the ylims...
            min_max = [self.linedens[0].get_data()[1].min(),self.linedens[0].get_data()[1].max()]
            dist = min_max[1]-min_max[0]
            if dist == 0:
                # flat data (e.g. t=0): pad so the ylims are not singular
                dist = abs(min_max[0]) if min_max[0] != 0 else 1.0
            min_max[0] -= 0.04*dist
            min_max[1] += 0.04*dist
            if self.GetPlotParam('stretch_colors'):
                tmp = max(abs(min_max[0]), abs(min_max[1]))
                min_max = [-tmp, tmp]
            self.axes.set_ylim(min_max)
            if self.GetPlotParam('set_v_min'):
                self.axes.set_ylim(bottom = self.GetPlotParam('v_min'))
            if self.GetPlotParam('set_v_max'):
                self.axes.set_ylim(top = self.GetPlotParam('v_max'))
            if self.GetPlotParam('show_shock'):
                plot_axes.move_marker_line(self, self.shock_line, 'x', self.parent.shock_loc)

            plot_axes.apply_limits(self)


        else: # Now refresh the plot if it is 2D
            self.cax.set_data(plot_axes.two_d_slice(self, self.dens_array()))

            if self.GetPlotParam('normalize_density'):
                self.cax.set_data(self.cax.get_array()/self.ppc0)


            self.ymin = 0
            self.ymax =  self.cax.get_array().shape[0]/self.c_omp*self.istep
            self.xmin = 0
            self.xmax =  self.cax.get_array().shape[1]/self.c_omp*self.istep
            self.cax.set_extent([self.xmin,self.xmax, self.ymin, self.ymax])
            plot_axes.apply_limits(self, (self.xmin, self.xmax), (self.ymin, self.ymax))

            horiz_axis, vert_axis = plot_axes.two_d_axes(self)
            self.axes.set_xlabel(plot_axes.AXIS_LABELS[horiz_axis], labelpad = self.parent.MainParamDict['xLabelPad'], color = theme.fg(), size = self.parent.MainParamDict['AxLabelSize'])
            self.axes.set_ylabel(plot_axes.AXIS_LABELS[vert_axis], labelpad = self.parent.MainParamDict['yLabelPad'], color = theme.fg(), size = self.parent.MainParamDict['AxLabelSize'])
            self.vmin = self.cax.get_array().min()
            if self.GetPlotParam('set_v_min'):
                self.vmin = self.GetPlotParam('v_min')
            self.vmax = self.cax.get_array().max()
            if self.GetPlotParam('set_v_max'):
                self.vmax = self.GetPlotParam('v_max')
            if self.GetPlotParam('UseDivCmap') and self.GetPlotParam('stretch_colors'):
                self.vmax = max(np.abs(self.vmin), self.vmax)
                self.vmin = -self.vmax
            self.cax.norm.vmin = self.vmin
            self.cax.norm.vmax = self.vmax


            if self.GetPlotParam('show_cbar'):
                self.CbarTickFormatter()
            if self.GetPlotParam('show_shock'):
                plot_axes.move_marker_line(self, self.shockline_2d, 'x', self.parent.shock_loc)

        if self.GetPlotParam('show_streamlines') and self.GetPlotParam('twoD'):
            streamlines.refresh_streamlines(self)

        if self.GetPlotParam('show_az_contours') and self.GetPlotParam('twoD'):
            streamlines.refresh_az_contours(self)

        if self.GetPlotParam('show_vectors') and self.GetPlotParam('twoD'):
            if not (hasattr(self, '_in_refresh') and self._in_refresh):
                vector_arrows.refresh_vectors(self)

        if self.GetPlotParam('show_cpu_domains'):
            self.FigWrap.UpdateCpuDomainLines()

    def CbarTickFormatter(self):
        ''' A helper function that sets the cbar ticks & labels. This used to be
        easier, but because I am no longer using the colorbar class i have to do
        stuff manually.'''
        clim = np.copy(self.cax.get_clim())
        if self.GetPlotParam('show_cbar'):
            if self.GetPlotParam('cnorm_type') == "Log":
                self.cbar.set_extent([np.log10(clim[0]),np.log10(clim[1]),0,1])
                self.axC.set_xlim(np.log10(clim[0]),np.log10(clim[1]))

            elif self.GetPlotParam('cnorm_type') == "Pow":
                # re-create the gradient with the data values
                # First make a colorbar in the negative region that is linear in the pow_space
                data_range = np.linspace(clim[0],clim[1],512)

                cbardata = PowerNormFunc(data_range, vmin = data_range[0], vmax = data_range[-1], gamma = self.GetPlotParam('cpow_num'), midpoint = self.GetPlotParam('div_midpoint'), div_cmap = self.GetPlotParam('UseDivCmap'), stretch_colors = self.GetPlotParam('stretch_colors'))
                cbardata = np.vstack((cbardata,cbardata))
                if self.parent.MainParamDict['HorizontalCbars']:
                    self.cbar.set_data(cbardata)
                    self.cbar.set_extent([clim[0],clim[1],0,1])
                    self.axC.set_xlim(clim[0],clim[1])
                else:
                    self.cbar.set_data(np.transpose(cbardata)[::-1])
                    self.cbar.set_extent([0,1,clim[0],clim[1]])
                    self.axC.set_ylim(clim[0],clim[1])
                    self.axC.locator_params(axis='y',nbins=6)

            elif self.GetPlotParam('cnorm_type') == "Linear" and self.GetPlotParam('UseDivCmap'):
                # re-create the gradient with the data values
                # First make a colorbar in the negative region that is linear in the pow_space
                data_range = np.linspace(clim[0],clim[1],512)

                cbardata = PowerNormFunc(data_range, vmin = data_range[0], vmax = data_range[-1], gamma = 1.0, div_cmap = self.GetPlotParam('UseDivCmap'), midpoint = self.GetPlotParam('div_midpoint'), stretch_colors = self.GetPlotParam('stretch_colors'))
                cbardata = np.vstack((cbardata,cbardata))
                if self.parent.MainParamDict['HorizontalCbars']:
                    self.cbar.set_data(cbardata)
                    self.cbar.set_extent([clim[0],clim[1],0,1])
                    self.axC.set_xlim(clim[0],clim[1])
                else:
                    self.cbar.set_data(np.transpose(cbardata)[::-1])
                    self.cbar.set_extent([0,1,clim[0],clim[1]])
                    self.axC.set_ylim(clim[0],clim[1])
                    self.axC.locator_params(axis='y',nbins=6)

            else:# self.GetPlotParam('cnorm_type') == "Linear":
                if self.parent.MainParamDict['HorizontalCbars']:
#                    self.cbar.set_data(self.gradient)
                    self.cbar.set_extent([clim[0],clim[1],0,1])
                    self.axC.set_xlim(clim[0],clim[1])
                else:
#                    self.cbar.set_data(np.transpose(self.gradient)[::-1])
                    self.cbar.set_extent([0,1,clim[0],clim[1]])
                    self.axC.set_ylim(clim[0],clim[1])
                    self.axC.locator_params(axis='y',nbins=6)

    def GetPlotParam(self, keyname):
        return self.FigWrap.GetPlotParam(keyname)

    def SetPlotParam(self, keyname, value, update_plot = True, NeedsRedraw = False):
        self.FigWrap.SetPlotParam(keyname, value, update_plot = update_plot, NeedsRedraw = NeedsRedraw)

    def OpenSettings(self):
        if self.settings_window is None:
            self.settings_window = DensSettings(self)
        else:
            self.settings_window.destroy()
            self.settings_window = DensSettings(self)


class DensSettings(Tk.Toplevel):
    def __init__(self, parent):
        self.parent = parent
        Tk.Toplevel.__init__(self)

        self.wm_title('Dens Plot (%d,%d) Settings' % self.parent.FigWrap.pos)
        self.parent = parent
        layout.body(self)
        self.protocol('WM_DELETE_WINDOW', self.OnClosing)
        self.bind('<Return>', self.TxtEnter)

        self.TwoDVar = Tk.IntVar(self) # Create a var to track whether or not to plot in 2-D
        self.TwoDVar.set(self.parent.GetPlotParam('twoD'))
        layout.header(self, two_d_var=self.TwoDVar, two_d_command=self.Change2d)

        ####
        # What to plot
        ####
        box = layout.group(self, 'Quantity')
        # the Radiobox Control to choose the Field Type
        self.DensList = ['dens', 'dens_i', 'dens_e', 'rho', 'divE', 'species']
        self.DensTypeVar  = Tk.IntVar()
        self.DensTypeVar.set(self.parent.GetPlotParam('dens_type'))

        # The species in this run, which Tristan v1 data does not split out
        app = self.parent.parent
        self.species = data_loading.species_list(app.PathDict['Flds'][app.TimeStep.value-1])

        for i in range(len(self.DensList)):
            ttk.Radiobutton(box,
                text=self.DensList[i],
                variable=self.DensTypeVar,
                command = self.RadioField,
                state = 'disabled' if self.DensList[i] == 'species' and not self.species else None,
                value=i).grid(row = i//3, column = i%3, sticky =Tk.W, **layout.PAD)

        if self.species:
            self.SpeciesNames = {self.species_name(*sp): sp[0] for sp in self.species}
            current = [name for name, num in self.SpeciesNames.items() if num == self.parent.GetPlotParam('dens_species')]
            current = current[0] if current else list(self.SpeciesNames)[0]
            self.SpeciesVar = Tk.StringVar(self)
            self.SpeciesVar.set(current)
            self.SpeciesVar.trace('w', self.SpeciesChanged)
            line = layout.row(box, 2)
            ttk.Label(line, text='Species:').pack(side=Tk.LEFT)
            ttk.OptionMenu(line, self.SpeciesVar, current, *tuple(self.SpeciesNames)).pack(side=Tk.LEFT, padx=4)

        # Normalize Density Var
        self.NormDVar = Tk.IntVar()
        self.NormDVar.set(self.parent.GetPlotParam('normalize_density'))
        layout.check(box, "Normalize to ppc0", self.NormDVar, self.NormPPCHandler).grid(
            row=3, column=0, columnspan=3, sticky=Tk.W, **layout.PAD)

        ####
        # Color and limits
        ####
        box = layout.group(self, 'Color & limits')
        # Now the field lim
        self.setZminVar = Tk.IntVar()
        self.setZminVar.set(self.parent.GetPlotParam('set_v_min'))
        self.setZminVar.trace('w', self.setZminChanged)

        self.setZmaxVar = Tk.IntVar()
        self.setZmaxVar.set(self.parent.GetPlotParam('set_v_max'))
        self.setZmaxVar.trace('w', self.setZmaxChanged)

        self.Zmin = Tk.StringVar()
        self.Zmin.set(str(self.parent.GetPlotParam('v_min')))

        self.Zmax = Tk.StringVar()
        self.Zmax.set(str(self.parent.GetPlotParam('v_max')))

        self.ZminEnter = layout.limit(box, 0, 0, 'Set min', self.setZminVar, self.Zmin)
        self.ZmaxEnter = layout.limit(box, 0, 2, 'Set max', self.setZmaxVar, self.Zmax)

        # Create the OptionMenu to chooses the cnorm_type:
        self.cnormvar = Tk.StringVar(self)
        self.cnormvar.set(self.parent.chartType) # default value
        self.cnormvar.trace('w', self.cnormChanged)
        # Now the gamma of the pow norm
        self.powGamma = Tk.StringVar()
        self.powGamma.set(str(self.parent.GetPlotParam('cpow_num')))
        self.GammaEnter = layout.color_norm(self, box, 1, self.cnormvar,
                                            self.parent.GetPlotParam('cnorm_type'), self.powGamma)

        # Control whether or not Cbar is shown
        self.CbarVar = Tk.IntVar()
        self.CbarVar.set(self.parent.GetPlotParam('show_cbar'))
        # Control whether or not diverging cmap is used
        self.DivVar = Tk.IntVar()
        self.DivVar.set(self.parent.GetPlotParam('UseDivCmap'))
        # Use full div cmap
        self.StretchVar = Tk.IntVar()
        self.StretchVar.set(self.parent.GetPlotParam('stretch_colors'))
        line = layout.row(box, 2)
        layout.check(line, "Color bar", self.CbarVar, self.CbarHandler).pack(side=Tk.LEFT)
        layout.check(line, "Diverging cmap", self.DivVar, self.DivHandler).pack(side=Tk.LEFT)
        layout.check(line, "Symmetric about zero", self.StretchVar, self.StretchHandler).pack(side=Tk.LEFT)

        self.InterpolVar = Tk.StringVar(self)
        self.InterpolVar.set(self.parent.GetPlotParam('interpolation')) # default value
        self.InterpolVar.trace('w', self.InterpolChanged)
        layout.choice(box, 3, 0, "Interpolation:", self.InterpolVar,
                      self.parent.GetPlotParam('interpolation'), self.parent.InterpolationMethods)

        ####
        # Axes and markers
        ####
        box = layout.group(self, 'Axes & markers')
        plot_axes.add_axis_buttons(box, self, self.parent, row=0, column=0, columnspan=3)

        self.ShockVar = Tk.IntVar()
        self.ShockVar.set(self.parent.GetPlotParam('show_shock'))
        self.CPUVar = Tk.IntVar()
        self.CPUVar.set(self.parent.GetPlotParam('show_cpu_domains'))
        self.ShowLabels = Tk.IntVar()
        self.ShowLabels.set(self.parent.GetPlotParam('show_labels'))
        line = layout.row(box, 1)
        layout.check(line, "Show shock", self.ShockVar, self.ShockVarHandler).pack(side=Tk.LEFT)
        layout.check(line, "Show CPU domains", self.CPUVar, self.CPUVarHandler).pack(side=Tk.LEFT)
        layout.check(line, "Label in 2D", self.ShowLabels, self.LabelHandler).pack(side=Tk.LEFT)

        ####
        # Overlays
        ####
        box = layout.group(self, 'Overlays (2D only)')
        vector_arrows.add_vector_buttons(self, self.parent, starting_row=0, frm=box)
        streamlines.add_streamline_buttons(self, self.parent, starting_row=1, frm=box)

    def ShockVarHandler(self, *args):
        if self.parent.GetPlotParam('show_shock')== self.ShockVar.get():
            pass
        else:
            if self.parent.GetPlotParam('twoD'):
                self.parent.shockline_2d.set_visible(self.ShockVar.get() and plot_axes.shows_axis(self.parent, 'x'))
            else:
                self.parent.shock_line.set_visible(self.ShockVar.get() and plot_axes.shows_axis(self.parent, 'x'))

            self.parent.SetPlotParam('show_shock', self.ShockVar.get())

    def CbarHandler(self, *args):
        if self.parent.GetPlotParam('show_cbar')== self.CbarVar.get():
            pass
        else:
            if self.parent.GetPlotParam('twoD'):
                self.parent.axC.set_visible(self.CbarVar.get())

            self.parent.SetPlotParam('show_cbar', self.CbarVar.get(), update_plot =self.parent.GetPlotParam('twoD'))

    def DivHandler(self, *args):
        if self.parent.GetPlotParam('UseDivCmap')== self.DivVar.get():
            pass
        elif self.parent.GetPlotParam('twoD'):
            self.parent.SetPlotParam('UseDivCmap', self.DivVar.get(),  NeedsRedraw = True)
        else:
            self.parent.SetPlotParam('UseDivCmap', self.DivVar.get(),  update_plot = False)


    def StretchHandler(self, *args):
        if self.parent.GetPlotParam('stretch_colors') == self.StretchVar.get():
            pass
        elif self.parent.GetPlotParam('twoD'):
            self.parent.SetPlotParam('stretch_colors', self.StretchVar.get(), NeedsRedraw = True)
        else:
            self.parent.SetPlotParam('stretch_colors', self.StretchVar.get(), update_plot = True)

    def cnormChanged(self, *args):
        if self.parent.GetPlotParam('cnorm_type')== self.cnormvar.get():
            pass
        elif self.parent.GetPlotParam('twoD'):
            self.parent.SetPlotParam('cnorm_type', self.cnormvar.get(), NeedsRedraw = True)
        else:
            self.parent.SetPlotParam('cnorm_type', self.cnormvar.get(), update_plot = False)


    def NormPPCHandler(self, *args):
        if self.parent.GetPlotParam('normalize_density')== self.NormDVar.get():
            pass
        elif np.isnan(self.parent.ppc0):
            self.NormDVar.set(self.parent.GetPlotParam('normalize_density'))
        else:
            self.SetLabel(self.parent.GetPlotParam('dens_type'), self.NormDVar.get())

            self.parent.SetPlotParam('normalize_density', self.NormDVar.get())#, update_plot = self.parent.GetPlotParam('dens_type')==0)

    def LabelHandler(self, *args):
        if self.parent.GetPlotParam('show_labels')== self.ShowLabels.get():
            pass
        else:
            if self.parent.GetPlotParam('twoD'):
                self.parent.an_2d.set_visible(self.ShowLabels.get())

            self.parent.SetPlotParam('show_labels', self.ShowLabels.get(), update_plot =self.parent.GetPlotParam('twoD'))

    def CPUVarHandler(self, *args):
        if self.parent.GetPlotParam('show_cpu_domains')== self.CPUVar.get():
            pass
        else:
            self.parent.SetPlotParam('show_cpu_domains', self.CPUVar.get(), update_plot = False)
            if self.parent.GetPlotParam('show_cpu_domains'):
                self.parent.FigWrap.SetCpuDomainLines()
            else: # We need to get remove of the cpu lines. Pop them out of the array and remove them from the list.
                self.parent.FigWrap.RemoveCpuDomainLines()
            self.parent.parent.canvas.draw_idle()

    def Change2d(self):
        if self.TwoDVar.get() == self.parent.GetPlotParam('twoD'):
            pass
        else:
            self.parent.SetPlotParam('spatial_y', self.TwoDVar.get(), update_plot = False)
            self.parent.SetPlotParam('twoD', self.TwoDVar.get())


    def ctypeChanged(self, *args):
        if self.ctypevar.get() == self.parent.chartType:
            pass
        else:
            self.parent.ChangePlotType(self.ctypevar.get())
            self.destroy()

    def InterpolChanged(self, *args):
        if self.InterpolVar.get() == self.parent.GetPlotParam('interpolation'):
            pass
        else:
            if self.parent.GetPlotParam('twoD'):
                self.parent.cax.set_interpolation(self.InterpolVar.get())
            self.parent.SetPlotParam('interpolation', self.InterpolVar.get())

    def setZminChanged(self, *args):
        if self.setZminVar.get() == self.parent.GetPlotParam('set_v_min'):
            pass
        else:
            self.parent.SetPlotParam('set_v_min', self.setZminVar.get())

    def setZmaxChanged(self, *args):
        if self.setZmaxVar.get() == self.parent.GetPlotParam('set_v_max'):
            pass
        else:
            self.parent.SetPlotParam('set_v_max', self.setZmaxVar.get())

    def TxtEnter(self, e):
        streamlines.streamlines_callback(self, update_plot=True)
        streamlines.az_contours_callback(self, update_plot=True)
        self.FieldsCallback()
        self.GammaCallback()

    def GammaCallback(self):
        try:
        #make sure the user types in a float
            if np.abs(float(self.powGamma.get()) - self.parent.GetPlotParam('cpow_num')) > 1E-4:
                if self.parent.GetPlotParam('twoD') and self.parent.GetPlotParam('cnorm_type')=='Pow':
                    self.parent.SetPlotParam('cpow_num', float(self.powGamma.get()), NeedsRedraw = True)

                else:
                    self.parent.SetPlotParam('cpow_num', float(self.powGamma.get()), update_plot = False)

        except ValueError:
            #if they type in random stuff, just set it ot the param value
            self.powGamma.set(str(self.parent.GetPlotParam('cpow_num')))


    def FieldsCallback(self):
        tkvarLimList = [self.Zmin, self.Zmax]
        plot_param_List = ['v_min', 'v_max']
        tkvarSetList = [self.setZminVar, self.setZmaxVar]
        to_reload = False
        for j in range(len(tkvarLimList)):
            try:
            #make sure the user types in a int
                if np.abs(float(tkvarLimList[j].get()) - self.parent.GetPlotParam(plot_param_List[j])) > 1E-4:
                    self.parent.SetPlotParam(plot_param_List[j], float(tkvarLimList[j].get()), update_plot = False)
                    to_reload += True*tkvarSetList[j].get()

            except ValueError:
                #if they type in random stuff, just set it ot the param value
                tkvarLimList[j].set(str(self.parent.GetPlotParam(plot_param_List[j])))
        if to_reload:
            self.parent.SetPlotParam('v_min', self.parent.GetPlotParam('v_min'))


    def RadioField(self):
        if self.DensTypeVar.get() == self.parent.GetPlotParam('dens_type'):
            pass
        else:
            self.SetLabel(self.DensTypeVar.get(), self.parent.GetPlotParam('normalize_density'))

            self.parent.SetPlotParam('dens_type', self.DensTypeVar.get())


    @staticmethod
    def species_name(num, mass, charge):
        name = '%d: q=%g, m=%g' % (num, charge, mass)
        return name + ' (massless)' if mass <= 0 else name

    def SetLabel(self, dens_type, normalized, species = None):
        '''Relabel the plot, which a refresh does not do, for a new density type.'''
        if self.parent.GetPlotParam('twoD'):
            self.parent.an_2d.set_text(self.parent.dens_label(dens_type, normalized, True, species))
        else:
            self.parent.axes.set_ylabel(self.parent.dens_label(dens_type, normalized, False, species),
                                        size = self.parent.parent.MainParamDict['AxLabelSize'])

    def SpeciesChanged(self, *args):
        species = self.SpeciesNames[self.SpeciesVar.get()]
        if species == self.parent.GetPlotParam('dens_species'):
            return
        showing = self.parent.GetPlotParam('dens_type') == 5
        if showing:
            self.SetLabel(5, self.parent.GetPlotParam('normalize_density'), species)
        self.parent.SetPlotParam('dens_species', species, update_plot = showing)

    def OnClosing(self):
        self.parent.settings_window = None
        self.destroy()
