'''Shared pieces for laying out the plot settings panes in titled groups.'''

import qt_compat as Tk
from qt_compat import ttk

PAD = {'padx': 4, 'pady': 2}
HINT = 'gray40'


def body(settings):
    '''The pane's frame, with one column the groups stretch across. It is
    settings.frm, as the shared helpers expect.'''
    settings.frm = ttk.Frame(settings, padding=6)
    settings.frm.pack(fill=Tk.BOTH, expand=True)
    settings.frm.columnconfigure(0, weight=1)
    settings._next_group = 1
    return settings.frm


def header(settings, interpolation_var=None, two_d_var=None, two_d_command=None):
    '''The top row: the chart type and, if given, the 2D toggle.'''
    top = ttk.Frame(settings.frm)
    top.grid(row=0, column=0, sticky=Tk.EW, **PAD)
    ttk.Label(top, text='Chart type:').pack(side=Tk.LEFT)
    settings.ctypevar = Tk.StringVar(settings)
    settings.ctypevar.set(settings.parent.chartType)
    settings.ctypevar.trace('w', settings.ctypeChanged)
    ttk.OptionMenu(top, settings.ctypevar, settings.parent.chartType,
                   *tuple(settings.parent.ChartTypes)).pack(side=Tk.LEFT, padx=4)
    if two_d_var is not None:
        ttk.Checkbutton(top, text='Show in 2-D', variable=two_d_var,
                        command=two_d_command).pack(side=Tk.LEFT, padx=(12, 0))
    return top


def group(settings, title):
    '''A titled box below the previous one.'''
    box = ttk.LabelFrame(settings.frm, text=title, padding=6)
    box.grid(row=settings._next_group, column=0, sticky=Tk.EW, **PAD)
    settings._next_group += 1
    return box


def footer(settings, text):
    ttk.Label(settings.frm, text=text, foreground=HINT, wraplength=420,
              justify=Tk.LEFT).grid(row=settings._next_group, column=0, sticky=Tk.W, **PAD)
    settings._next_group += 1


def row(box, r, column=0, columnspan=6):
    '''A frame to pack a line of controls into, gridded at row r of box.'''
    line = ttk.Frame(box)
    line.grid(row=r, column=column, columnspan=columnspan, sticky=Tk.W, **PAD)
    return line


def limit(box, r, c, text, check_var, value_var, width=8):
    '''A "[x] text [value]" pair in columns c and c + 1.'''
    ttk.Checkbutton(box, text=text, variable=check_var).grid(row=r, column=c, sticky=Tk.W, **PAD)
    entry = ttk.Entry(box, textvariable=value_var, width=width)
    entry.grid(row=r, column=c + 1, sticky=Tk.W, **PAD)
    return entry


def choice(box, r, c, text, var, current, options, command=None):
    '''A "text: [menu]" pair in columns c and c + 1.'''
    ttk.Label(box, text=text).grid(row=r, column=c, sticky=Tk.W, **PAD)
    kw = {} if command is None else {'command': command}
    menu = ttk.OptionMenu(box, var, current, *tuple(options), **kw)
    menu.grid(row=r, column=c + 1, sticky=Tk.W + Tk.E, **PAD)
    return menu


def check(box, text, var, command=None):
    kw = {} if command is None else {'command': command}
    return ttk.Checkbutton(box, text=text, variable=var, **kw)


def color_norm(settings, box, r, cnormvar, current, gamma_var):
    '''Color norm menu and the gamma of the power norm, with what it does.'''
    line = row(box, r)
    ttk.Label(line, text='Color norm:').pack(side=Tk.LEFT)
    ttk.OptionMenu(line, cnormvar, current, 'Pow', 'Linear').pack(side=Tk.LEFT, padx=4)
    ttk.Label(line, text='gamma').pack(side=Tk.LEFT, padx=(8, 2))
    entry = ttk.Entry(line, textvariable=gamma_var, width=6)
    entry.pack(side=Tk.LEFT)
    ttk.Label(line, text='Pow: sign(d)·|d|^gamma', foreground=HINT).pack(side=Tk.LEFT, padx=(8, 0))
    return entry


def group_in(frm, title, r):
    '''A titled box at row r of frm, for panes not built with body().'''
    box = ttk.LabelFrame(frm, text=title, padding=6)
    box.grid(row=r, column=0, sticky=Tk.EW, **PAD)
    return box
