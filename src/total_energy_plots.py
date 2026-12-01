#!/usr/bin/env python
import qt_compat as Tk
import settings_layout as layout
from qt_compat import ttk
import matplotlib
import theme
import numpy as np
import numpy.ma as ma
import new_cmaps
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as PathEffects
import matplotlib.transforms as mtransforms

class TotEnergyPanel:
    # A dictionary of all of the parameters for this plot with the default parameters,
    # For the config file loading to work, the dictionary can only contain strings,
    # bools, ints, or floats.
    plot_param_dict = {'twoD': 0,
                       'show_prtl_KE': True,
                       'show_field_E': True,
                       'show_ion_E': False,
                       'show_electron_E': False,
                       'show_total_E': True,
                       'show_Bx_energy': False,
                       'show_By_energy': False,
                       'show_Bz_energy': False,
                       'show_Ex_energy': False,
                       'show_Ey_energy': False,
                        'show_Ez_energy': False,

                       'show_Bz_energy': False,
                       'show_B_E': False,
                       'show_E_E': False,
                       'y_min': 0,
                       'y_max' : 10,
                       'set_y_min': False,
                       'set_y_max': False,
                       'show_legend': True,
                       'show_current_time': True,
                       'x_min': 0,
                       'x_max' : 10,
                       'set_x_min': False,
                       'set_x_max': False,
                       'yLog': True,
                       'spatial_x': False,
                       'spatial_y': False,
                       'legend_loc': 'N/A',
                       'face_color': 'gainsboro'}

    # We need the types of all the parameters for the config file

    def __init__(self, parent, figwrapper):
        self.settings_window = None
        self.FigWrap = figwrapper
        self.parent = parent
        self.ChartTypes = self.FigWrap.PlotTypeDict.keys()
        self.chartType = self.FigWrap.chartType
        self.figure = self.FigWrap.figure
    def ChangePlotType(self, str_arg):
        self.FigWrap.ChangeGraph(str_arg)

    def set_plot_keys(self):
        '''A helper function that will insure that each hdf5 file will only be
        opened once per time step'''
        # First make sure that time is loaded so we can show the current time on the plot.
        self.arrs_needed = ['time']
        return self.arrs_needed

    def LoadData(self):
        ''' A Helper function that loads the data for the plot'''
        self.time = self.FigWrap.LoadKey('time')


    def draw(self):

        ''' A function that draws the data. In the interest in speeding up the
        code, draw should only be called when you want to recreate the whole
        figure, i.e. it  will be slow. Most times you will only want to update
        what has changed in the figure. This will be done in a function called
        refresh, that should be much much faster.'''

        # Set the tick color
        tick_color = theme.fg()

        # Create a gridspec to handle spacing better
        self.gs = gridspec.GridSpecFromSubplotSpec(100,100, subplot_spec = self.parent.CellSpec(self.FigWrap.pos))
        self.axes = self.figure.add_subplot(self.gs[self.parent.axes_extent[0]:self.parent.axes_extent[1], self.parent.axes_extent[2]:self.parent.axes_extent[3]])

        self.prtlcolor = new_cmaps.cmaps[self.parent.MainParamDict['ColorMap']](0.2)
        self.totalcolor = new_cmaps.cmaps[self.parent.MainParamDict['ColorMap']](0.0)
        self.fieldcolor = new_cmaps.cmaps[self.parent.MainParamDict['ColorMap']](0.8)

        self.electron_plot = self.axes.plot(self.parent.TotalEnergyTimes, self.parent.TotalElectronEnergy,
                                            ls= ':', marker = '^', markeredgecolor = self.prtlcolor,
                                            color = self.prtlcolor, visible = self.GetPlotParam('show_electron_E'))
        self.ion_plot = self.axes.plot(self.parent.TotalEnergyTimes,  self.parent.TotalIonEnergy,
                                       ls= ':', marker = 'v', markeredgecolor = self.prtlcolor,
                                       color = self.prtlcolor, visible = self.GetPlotParam('show_ion_E'))
        self.prtl_plot = self.axes.plot(self.parent.TotalEnergyTimes, self.parent.TotalElectronEnergy + self.parent.TotalIonEnergy,
                                        ls= ':', marker = 'd', markeredgecolor = self.prtlcolor,
                                        color = self.prtlcolor, visible = self.GetPlotParam('show_prtl_KE'))


        self.Bx_plot = self.axes.plot(self.parent.TotalEnergyTimes, self.parent.TotalBxEnergy,
                                           ls= ':', marker = '1', markeredgecolor = self.fieldcolor,
                                           color = self.fieldcolor, visible = self.GetPlotParam('show_Bx_energy'))
        self.By_plot = self.axes.plot(self.parent.TotalEnergyTimes, self.parent.TotalByEnergy,
                                           ls= ':', marker = '2', markeredgecolor = self.fieldcolor,
                                           color = self.fieldcolor, visible = self.GetPlotParam('show_By_energy'))
        self.Bz_plot = self.axes.plot(self.parent.TotalEnergyTimes, self.parent.TotalBzEnergy,
                                           ls= ':', marker = '3', markeredgecolor = self.fieldcolor,
                                           color = self.fieldcolor, visible = self.GetPlotParam('show_Bz_energy'))

        self.Ex_plot = self.axes.plot(self.parent.TotalEnergyTimes, self.parent.TotalExEnergy,
                                           ls= ':', marker = '4', markeredgecolor = 'green',
                                           color = 'green', visible = self.GetPlotParam('show_Ex_energy'))
        self.Ey_plot = self.axes.plot(self.parent.TotalEnergyTimes, self.parent.TotalEyEnergy,
                                           ls= ':', marker = 'h', markeredgecolor = 'green',
                                           color = 'green', visible = self.GetPlotParam('show_Ey_energy'))
        self.Ez_plot = self.axes.plot(self.parent.TotalEnergyTimes, self.parent.TotalEzEnergy,
                                           ls= ':', marker = 'X', markeredgecolor = 'green',
                                           color = 'green', visible = self.GetPlotParam('show_Ez_energy'))

        self.mag_plot = self.axes.plot(self.parent.TotalEnergyTimes, self.parent.TotalMagEnergy,
                                       ls= ':', marker = '*',  markersize = 10, markeredgecolor = self.fieldcolor,
                                       color = self.fieldcolor, visible = self.GetPlotParam('show_B_E'))
        self.e_plot = self.axes.plot(self.parent.TotalEnergyTimes, self.parent.TotalElectricEnergy,
                                     ls= ':', marker = 's', markeredgecolor = self.fieldcolor,
                                     color = self.fieldcolor, visible = self.GetPlotParam('show_E_E'))
        self.field_plot = self.axes.plot(self.parent.TotalEnergyTimes, self.parent.TotalMagEnergy + self.parent.TotalElectricEnergy,
                                         ls= ':', marker = 'o', markeredgecolor = self.fieldcolor,
                                         color = self.fieldcolor, visible = self.GetPlotParam('show_field_E'))

        self.total_plot = self.axes.plot(self.parent.TotalEnergyTimes, self.parent.TotalMagEnergy + self.parent.TotalElectricEnergy + self.parent.TotalElectronEnergy + self.parent.TotalIonEnergy,
                                         ls= ':', marker = 'x', markeredgecolor = self.totalcolor,
                                         color = self.totalcolor, visible = self.GetPlotParam('show_total_E'))


        self.cur_time = self.axes.axvline(self.time, linewidth = 1.5, linestyle = '--',
                                          color = theme.fg(), alpha = .4,
                                          visible = self.GetPlotParam('show_current_time'))


        if int(matplotlib.__version__[0]) < 2:
            self.axes.set_axis_bgcolor(self.GetPlotParam('face_color'))
        else:
            self.axes.set_facecolor(theme.axes_face(self.GetPlotParam('face_color')))

        self.axes.tick_params(labelsize = self.parent.MainParamDict['NumFontSize'], color=tick_color)


        if self.GetPlotParam('yLog'):
            self.axes.set_yscale('log')

        # fancy code to make sure that matplotlib sets its limits
        # only based on visible lines
        self.key_list = ['show_total_E', 'show_prtl_KE', 'show_ion_E', 'show_electron_E', 'show_field_E', 'show_E_E',
                                'show_B_E', 'show_Bx_energy', 'show_By_energy', 'show_Bz_energy',
                                'show_Ex_energy', 'show_Ey_energy', 'show_Ez_energy']
        self.plot_list = [self.total_plot[0], self.prtl_plot[0], self.ion_plot[0], self.electron_plot[0], self.field_plot[0],
                                self.e_plot[0], self.mag_plot[0],
                                self.Bx_plot[0], self.By_plot[0], self.Bz_plot[0],
                                self.Ex_plot[0], self.Ey_plot[0], self.Ez_plot[0]]
        self.label_names = ['Prtl+Field', 'Particles', 'Ions', 'Electrons', 'EM Field', 'Electric Field', 'Magnetic Field',
                            r'$B_x^2$', r'$B_y^2$', r'$B_z^2$', r'$E_x^2$', r'$E_y^2$', r'$E_z^2$']
        xmin_max = [np.inf, -np.inf]
        ymin_max = [np.inf, -np.inf]
        for i in range(len(self.plot_list)):
            line = self.plot_list[i]
            if self.GetPlotParam(self.key_list[i]):
                xmin_max[0] = min(xmin_max[0], np.min(line.get_xdata()))
                xmin_max[1] = max(xmin_max[1], np.max(line.get_xdata()))
                ymin_max[0] = min(ymin_max[0], np.min(line.get_ydata()))
                ymin_max[1] = max(ymin_max[1], np.max(line.get_ydata()))

        if np.isinf(xmin_max[0]):
            xmin_max=[None, None]
            ymin_max=[None, None]

        if self.GetPlotParam('yLog'):
            for i in range(2):
                if ymin_max[i] <= 0:
                    ymin_max[i] = None
                if ymin_max[i] is not None:
                    ymin_max[i] = np.log10(ymin_max[i])


        if ymin_max[0] is not None and ymin_max[1] is not None:
            dist = ymin_max[1]-ymin_max[0]
            ymin_max[0] -= 0.04*dist
            ymin_max[1] += 0.04*dist
            if self.GetPlotParam('yLog'):
                ymin_max = [10**elm for elm in ymin_max]

        self.axes.set_xlim(xmin_max)
        self.axes.set_ylim(ymin_max)

        if self.GetPlotParam('set_y_min'):
            self.axes.set_ylim(bottom = self.GetPlotParam('y_min'))
        if self.GetPlotParam('set_y_max'):
            self.axes.set_ylim(top = self.GetPlotParam('y_max'))

        if self.GetPlotParam('set_x_min'):
            self.axes.set_xlim(left = self.GetPlotParam('x_min'))
        if self.GetPlotParam('set_x_max'):
            self.axes.set_xlim(right = self.GetPlotParam('x_max'))

        # now make the total energy legend
        legend_handles = []
        legend_labels = []
        for i in range(len(self.key_list)):
            if self.GetPlotParam(self.key_list[i]):
                legend_handles.append(self.plot_list[i])
                legend_labels.append(self.label_names[i])
        self.legend = self.axes.legend(legend_handles, legend_labels,
        framealpha = .05, fontsize = self.parent.MainParamDict['legendLabelSize'], loc = 1)
        self.legend.get_frame().set_facecolor('k')
        self.legend.get_frame().set_linewidth(0.0)
        if not self.GetPlotParam('show_legend'):
            self.legend.set_visible(False)

        self.legend.set_draggable(True, update = 'loc')
        if self.GetPlotParam('legend_loc') != 'N/A':
            tmp_tup = float(self.GetPlotParam('legend_loc').split()[0]),float(self.GetPlotParam('legend_loc').split()[1])
            self.legend._set_loc(tmp_tup)

        self.axes.set_xlabel(r'$t\ \  [\omega^{-1}_{pe}]$', labelpad = self.parent.MainParamDict['xLabelPad'], color = theme.fg(), size = self.parent.MainParamDict['AxLabelSize'])
        self.axes.set_ylabel('Energy [arb. unit]', labelpad = self.parent.MainParamDict['yLabelPad'], color = theme.fg(), size = self.parent.MainParamDict['AxLabelSize'])

    def refresh(self):

        '''This is a function that will be called only if self.axes already
        holds a total energy type plot. We only update things that have changed & are
        shown.  If hasn't changed or isn't shown, don't touch it. The difference
        between this and last time, is that we won't actually do any drawing in
        the plot. The plot will be redrawn after all subplots are refreshed. '''

        self.electron_plot[0].set_data(self.parent.TotalEnergyTimes, self.parent.TotalElectronEnergy)
        self.ion_plot[0].set_data(self.parent.TotalEnergyTimes, self.parent.TotalIonEnergy)
        self.prtl_plot[0].set_data(self.parent.TotalEnergyTimes, self.parent.TotalElectronEnergy + self.parent.TotalIonEnergy)
        self.mag_plot[0].set_data(self.parent.TotalEnergyTimes, self.parent.TotalMagEnergy)
        self.e_plot[0].set_data(self.parent.TotalEnergyTimes, self.parent.TotalElectricEnergy)
        self.field_plot[0].set_data(self.parent.TotalEnergyTimes, self.parent.TotalMagEnergy + self.parent.TotalElectricEnergy)
        self.total_plot[0].set_data(self.parent.TotalEnergyTimes, self.parent.TotalMagEnergy + self.parent.TotalElectricEnergy + self.parent.TotalElectronEnergy + self.parent.TotalIonEnergy)
        self.Bx_plot[0].set_data(self.parent.TotalEnergyTimes, self.parent.TotalBxEnergy)
        self.By_plot[0].set_data(self.parent.TotalEnergyTimes, self.parent.TotalByEnergy)
        self.Bz_plot[0].set_data(self.parent.TotalEnergyTimes, self.parent.TotalBzEnergy)
        self.Ex_plot[0].set_data(self.parent.TotalEnergyTimes, self.parent.TotalExEnergy)
        self.Ey_plot[0].set_data(self.parent.TotalEnergyTimes, self.parent.TotalEyEnergy)
        self.Ez_plot[0].set_data(self.parent.TotalEnergyTimes, self.parent.TotalEzEnergy)

        self.cur_time.set_xdata([self.time,self.time])
        # fancy code to make sure that matplotlib sets its limits
        # based only on the visible lines.

        xmin_max = [np.inf, -np.inf]
        ymin_max = [np.inf, -np.inf]
        for i in range(len(self.plot_list)):
            line = self.plot_list[i]
            if self.GetPlotParam(self.key_list[i]):
                xmin_max[0] = min(xmin_max[0], np.min(line.get_xdata()))
                xmin_max[1] = max(xmin_max[1], np.max(line.get_xdata()))
                ymin_max[0] = min(ymin_max[0], np.min(line.get_ydata()))
                ymin_max[1] = max(ymin_max[1], np.max(line.get_ydata()))

        if np.isinf(xmin_max[0]):
            xmin_max=[None, None]
            ymin_max=[None, None]

        if self.GetPlotParam('yLog'):
            for i in range(2):
                if ymin_max[i] <= 0:
                    ymin_max[i] = None
                if ymin_max[i] is not None:
                    ymin_max[i] = np.log10(ymin_max[i])


        if ymin_max[0] is not None and ymin_max[1] is not None:
            tdist = xmin_max[1]-xmin_max[0]
            xmin_max[0] -= 0.04*tdist
            xmin_max[1] += 0.04*tdist

            dist = ymin_max[1]-ymin_max[0]
            ymin_max[0] -= 0.04*dist
            ymin_max[1] += 0.04*dist
            if self.GetPlotParam('yLog'):
                ymin_max = [10**elm for elm in ymin_max]

        self.axes.set_xlim(xmin_max)
        self.axes.set_ylim(ymin_max)

        # Set a new lims if the user chooses to do so.
        if self.GetPlotParam('set_y_min'):
            self.axes.set_ylim(bottom = self.GetPlotParam('y_min'))
        if self.GetPlotParam('set_y_max'):
            self.axes.set_ylim(top = self.GetPlotParam('y_max'))

#        self.axes.set_xlim(self.LimFinder(self.parent.TotalEnergyTimes))
        if self.GetPlotParam('set_x_min'):
            self.axes.set_xlim(left = self.GetPlotParam('x_min'))
        if self.GetPlotParam('set_x_max'):
            self.axes.set_xlim(right = self.GetPlotParam('x_max'))

    def GetPlotParam(self, keyname):
        return self.FigWrap.GetPlotParam(keyname)

    def SetPlotParam(self, keyname, value, update_plot = True):
        self.FigWrap.SetPlotParam(keyname, value, update_plot = update_plot)

    def OpenSettings(self):
        if self.settings_window is None:
            self.settings_window = TotEnergySettings(self)
        else:
            self.settings_window.destroy()
            self.settings_window = TotEnergySettings(self)


class TotEnergySettings(Tk.Toplevel):
    def __init__(self, parent):
        self.parent = parent
        Tk.Toplevel.__init__(self)

        self.wm_title('TotEnergy (%d,%d) Settings' % self.parent.FigWrap.pos)
        self.parent = parent
        layout.body(self)
        self.protocol('WM_DELETE_WINDOW', self.OnClosing)
        self.bind('<Return>', self.TxtEnter)
        layout.header(self)

        def show(box, r, c, text, attr, param):
            var = Tk.IntVar(self)
            var.set(self.parent.GetPlotParam(param))
            setattr(self, attr, var)
            layout.check(box, text, var, self.Selector).grid(row=r, column=c, sticky=Tk.W, **layout.PAD)

        box = layout.group(self, 'Particle energy')
        show(box, 0, 0, "Electrons", 'ShowElectronVar', 'show_electron_E')
        show(box, 0, 1, "Ions", 'ShowIonVar', 'show_ion_E')
        show(box, 1, 0, "Total particles", 'ShowPrtlVar', 'show_prtl_KE')
        show(box, 1, 1, "E&M + particles", 'ShowTotalVar', 'show_total_E')

        box = layout.group(self, 'Field energy')
        show(box, 0, 0, "Magnetic field", 'ShowMagVar', 'show_B_E')
        show(box, 0, 1, "Electric field", 'ShowEVar', 'show_E_E')
        show(box, 0, 2, "Total E&M fields", 'ShowFieldVar', 'show_field_E')
        show(box, 1, 0, "B_x*B_x", 'ShowBxVar', 'show_Bx_energy')
        show(box, 1, 1, "B_y*B_y", 'ShowByVar', 'show_By_energy')
        show(box, 1, 2, "B_z*B_z", 'ShowBzVar', 'show_Bz_energy')
        show(box, 2, 0, "E_x*E_x", 'ShowExVar', 'show_Ex_energy')
        show(box, 2, 1, "E_y*E_y", 'ShowEyVar', 'show_Ey_energy')
        show(box, 2, 2, "E_z*E_z", 'ShowEzVar', 'show_Ez_energy')

        box = layout.group(self, 'Axes & display')
        # Now the x & y lim
        self.setZminVar = Tk.IntVar()
        self.setZminVar.set(self.parent.GetPlotParam('set_y_min'))
        self.setZminVar.trace('w', self.setZminChanged)

        self.setZmaxVar = Tk.IntVar()
        self.setZmaxVar.set(self.parent.GetPlotParam('set_y_max'))
        self.setZmaxVar.trace('w', self.setZmaxChanged)

        self.Zmin = Tk.StringVar()
        self.Zmin.set(str(self.parent.GetPlotParam('y_min')))

        self.Zmax = Tk.StringVar()
        self.Zmax.set(str(self.parent.GetPlotParam('y_max')))

        self.setXminVar = Tk.IntVar()
        self.setXminVar.set(self.parent.GetPlotParam('set_x_min'))
        self.setXminVar.trace('w', self.setXminChanged)

        self.setXmaxVar = Tk.IntVar()
        self.setXmaxVar.set(self.parent.GetPlotParam('set_x_max'))
        self.setXmaxVar.trace('w', self.setXmaxChanged)

        self.Xmin = Tk.StringVar()
        self.Xmin.set(str(self.parent.GetPlotParam('x_min')))

        self.Xmax = Tk.StringVar()
        self.Xmax.set(str(self.parent.GetPlotParam('x_max')))

        self.XminEnter = layout.limit(box, 0, 0, 'Set x min', self.setXminVar, self.Xmin)
        self.XmaxEnter = layout.limit(box, 0, 2, 'Set x max', self.setXmaxVar, self.Xmax)
        self.ZminEnter = layout.limit(box, 1, 0, 'Set y min', self.setZminVar, self.Zmin)
        self.ZmaxEnter = layout.limit(box, 1, 2, 'Set y max', self.setZmaxVar, self.Zmax)

        # Now whether or not the y axes should be in logspace
        self.yLogVar = Tk.IntVar()
        self.yLogVar.set(self.parent.GetPlotParam('yLog'))
        self.yLogVar.trace('w', self.yLogChanged)

        self.LegendVar = Tk.IntVar()
        self.LegendVar.set(self.parent.GetPlotParam('show_legend'))
        self.LegendVar.trace('w', self.showLegendChanged)

        self.CurTimeVar = Tk.IntVar()
        self.CurTimeVar.set(self.parent.GetPlotParam('show_current_time'))
        self.CurTimeVar.trace('w', self.showtimeChanged)

        line = layout.row(box, 2)
        layout.check(line, 'Log y-axis', self.yLogVar).pack(side=Tk.LEFT)
        layout.check(line, 'Legend', self.LegendVar).pack(side=Tk.LEFT)
        layout.check(line, 'Mark current time', self.CurTimeVar).pack(side=Tk.LEFT)

    def ctypeChanged(self, *args):
        if self.ctypevar.get() == self.parent.chartType:
            pass
        else:
            self.parent.ChangePlotType(self.ctypevar.get())
            self.destroy()

    def setZminChanged(self, *args):
        if self.setZminVar.get() == self.parent.GetPlotParam('set_y_min'):
            pass
        else:
            self.parent.SetPlotParam('set_y_min', self.setZminVar.get())

    def setZmaxChanged(self, *args):
        if self.setZmaxVar.get() == self.parent.GetPlotParam('set_y_max'):
            pass
        else:
            self.parent.SetPlotParam('set_y_max', self.setZmaxVar.get())

    def setXminChanged(self, *args):
        if self.setXminVar.get() == self.parent.GetPlotParam('set_x_min'):
            pass
        else:
            self.parent.SetPlotParam('set_x_min', self.setXminVar.get())

    def setXmaxChanged(self, *args):
        if self.setXmaxVar.get() == self.parent.GetPlotParam('set_x_max'):
            pass
        else:
            self.parent.SetPlotParam('set_x_max', self.setXmaxVar.get())


    def yLogChanged(self, *args):
        if self.yLogVar.get() == self.parent.GetPlotParam('yLog'):
            pass
        else:
            if self.yLogVar.get():
                self.parent.axes.set_yscale('log')
            else:
                self.parent.axes.set_yscale('linear')

            self.parent.SetPlotParam('yLog', self.yLogVar.get())

    def showLegendChanged(self, *args):
        if self.LegendVar.get() == self.parent.GetPlotParam('show_legend'):
            pass
        else:
            self.parent.legend.set_visible(self.LegendVar.get())
            self.parent.SetPlotParam('show_legend', self.LegendVar.get())

    def showtimeChanged(self, *args):
        if self.CurTimeVar.get() == self.parent.GetPlotParam('show_current_time'):
            pass
        else:
            self.parent.cur_time.set_visible(self.CurTimeVar.get())
            self.parent.SetPlotParam('show_current_time', self.CurTimeVar.get())


    def Selector(self):
        # Repeat the lists to remember the order
        # self.parent.key_list = ['show_prtl_KE', 'show_ion_E', 'show_electron_E', 'show_field_E', 'show_E_E', 'show_B_E']
        # self.parent.plot_list = [self.prtl_plot[0], self.ion_plot[0], self.electron_plot[0], self.field_plot[0], self.e_plot[0], self.mag_plot[0]]
        # self.parent.label_names = ['Particles', 'Ions', 'Electrons', 'EM Field', 'Electric Field', 'Magnetic Field']
        VarList = [self.ShowTotalVar, self.ShowPrtlVar,  self.ShowIonVar, self.ShowElectronVar, self.ShowFieldVar, self.ShowEVar, self.ShowMagVar,
                self.ShowBxVar, self.ShowByVar , self.ShowBzVar, self.ShowExVar, self.ShowEyVar, self.ShowEzVar]

        # Update current legend position
        if self.parent.legend._get_loc() != 1:
            self.parent.SetPlotParam('legend_loc', ' '.join(str(x) for x in self.parent.legend._get_loc()), update_plot = False)

        # First set the visibility of the plots to their new value
        for i in range(len(self.parent.key_list)):
            if self.parent.GetPlotParam(self.parent.key_list[i]) != VarList[i].get():
                self.parent.plot_list[i].set_visible(VarList[i].get())
                self.parent.SetPlotParam(self.parent.key_list[i], VarList[i].get(), update_plot = False)

        # Now create a new legend with only the visible lines:
        legend_handles = []
        legend_labels = []
        for i in range(len(self.parent.key_list)):
            if VarList[i].get():
                legend_handles.append(self.parent.plot_list[i])
                legend_labels.append(self.parent.label_names[i])
        self.parent.legend = self.parent.axes.legend(legend_handles, legend_labels,
        framealpha = .05, fontsize = self.parent.parent.MainParamDict['legendLabelSize'], loc = 1)
        self.parent.legend.set_visible(self.parent.GetPlotParam('show_legend'))
        self.parent.legend.get_frame().set_facecolor('k')
        self.parent.legend.get_frame().set_linewidth(0.0)
        self.parent.legend.set_draggable(True, update='loc')
        tmp_tup = 1
        if self.parent.GetPlotParam('legend_loc') != 'N/A':
            tmp_tup = float(self.parent.GetPlotParam('legend_loc').split()[0]),float(self.parent.GetPlotParam('legend_loc').split()[1])
            self.parent.legend._set_loc(tmp_tup)
        self.parent.legend._set_loc(tmp_tup)

        # Force a plot refresh
        self.parent.SetPlotParam(self.parent.key_list[0], VarList[0].get())

    def TxtEnter(self, e):
        self.FieldsCallback()

    def FieldsCallback(self):
        tkvarLimList = [self.Zmin, self.Zmax, self.Xmin, self.Xmax]
        plot_param_List = ['y_min', 'y_max', 'x_min', 'x_max']
        tkvarSetList = [self.setZminVar, self.setZmaxVar, self.setXminVar, self.setXmaxVar]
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
            self.parent.SetPlotParam('y_min', self.parent.GetPlotParam('y_min'))


    def OnClosing(self):
        self.parent.settings_window = None
        self.destroy()
