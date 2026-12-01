"""'Origin at box center' measures the displayed coordinates from the middle of the box."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import plot_axes


class FakeMain:
    def __init__(self, center=True, shape=(1, 20, 40)):
        self.MaxZInd, self.MaxYInd, self.MaxXInd = np.array(shape) - 1
        self.istep = 2
        self.c_omp = 4.0
        self.shock_loc = 7.0
        self.MainParamDict = {'CenterOrigin': center, '2DSlicePlane': 0,
                              'SetxLim': True, 'SetyLim': True, 'xLimsRelative': False,
                              'xLeft': -5.0, 'xRight': 5.0, 'yBottom': -1.0, 'yTop': 2.0}


class FakePanel:
    def __init__(self, main, two_d=True):
        self.parent = main
        self.params = {'plot_axis': 0, 'twoD': two_d, 'rotate_90': False}
        self.axes = plt.figure().add_subplot()

    def GetPlotParam(self, key):
        return self.params[key]


def test_offset_is_half_the_domain_only_when_on():
    # 40 cells of istep/c_omp = 0.5 make a box 20 long in x, 10 in y.
    assert plot_axes.origin_offset(FakeMain(), 'x') == 10.0
    assert plot_axes.origin_offset(FakeMain(), 'y') == 5.0
    assert plot_axes.origin_offset(FakeMain(center=False), 'x') == 0.0
    assert plot_axes.origin_offset(FakeMain(), None) == 0.0


def test_limits_are_read_from_the_centre():
    panel = FakePanel(FakeMain())
    assert plot_axes.limits_for_axis(panel, 'x') == (5.0, 15.0)
    assert plot_axes.limits_for_axis(panel, 'y') == (4.0, 7.0)


def test_shock_relative_limits_ignore_the_centre():
    main = FakeMain()
    main.MainParamDict['xLimsRelative'] = True
    assert plot_axes.limits_for_axis(FakePanel(main), 'x') == (2.0, 12.0)


def test_ticks_are_labelled_from_the_centre():
    panel = FakePanel(FakeMain())
    panel.axes.set_xlim(0, 20)
    panel.axes.set_ylim(0, 10)
    plot_axes.apply_origin(panel)
    panel.axes.figure.canvas.draw()

    xticks = panel.axes.xaxis.get_major_ticks()
    labels = {t.get_loc(): float(t.label1.get_text().replace('\N{MINUS SIGN}', '-'))
              for t in xticks if 0 <= t.get_loc() <= 20}
    # The box centre is labelled 0 and the walls +-10.
    assert labels[10.0] == 0
    assert labels[0.0] == -10
    assert labels[20.0] == 10
    assert panel.axes.format_coord(12.5, 5.0).replace('\N{MINUS SIGN}', '-').startswith('x=2.5')


def test_ticks_untouched_when_off():
    panel = FakePanel(FakeMain(center=False))
    plot_axes.apply_origin(panel)
    assert not isinstance(panel.axes.xaxis.get_major_formatter(), plot_axes.OffsetFormatter)
