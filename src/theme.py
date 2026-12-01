'''Iseult's look: one place for the colours, fonts and tick style of both
the window (Qt) and the figure (matplotlib), in a light and a dark variant.

The panels never name a colour for their axes, labels or ticks themselves;
they ask this module (fg(), axes_face()) or leave it to the matplotlib
rcParams set here. Switching theme is then: apply_mpl() and install(), then
redraw the figure so every artist is made again with the new colours.

Only flat colours are used, no gradients or shadows: Iseult is mostly run
over VNC, where those are slow to send.
'''
import os

import matplotlib

LIGHT, DARK = 'light', 'dark'
THEMES = (LIGHT, DARK)

# Each palette has the window colours (Qt) and the figure colours
# (matplotlib). 'accent' is the one colour that marks what is selected or
# active.
PALETTES = {
    LIGHT: {
        'window':      '#f4f5f7',
        'surface':     '#ffffff',
        'surface_alt': '#eceef2',
        'border':      '#d5d9e0',
        'text':        '#1f2329',
        'muted':       '#626b77',
        'accent':      '#2f6fdb',
        'accent_text': '#ffffff',
        'hover':       '#e3e7ee',
        'accent_soft': '#dce7fb',
        # The figure
        'fig_bg':      '#ffffff',
        'axes_bg':     '#f3f4f6',
        'axes_fg':     '#1f2329',
    },
    DARK: {
        'window':      '#1d1f23',
        'surface':     '#25282d',
        'surface_alt': '#2c3036',
        'border':      '#3a3f47',
        'text':        '#e4e7eb',
        'muted':       '#99a1ad',
        'accent':      '#5b93f0',
        'accent_text': '#0f1114',
        'hover':       '#33373e',
        'accent_soft': '#27395a',
        # The figure
        'fig_bg':      '#1d1f23',
        'axes_bg':     '#272a30',
        'axes_fg':     '#d3d7dd',
    },
}

# The background panels were given before there were themes. A panel still
# set to it is drawn with the theme's own axes background instead; any other
# colour the user picked is kept.
LEGACY_AXES_FACE = 'gainsboro'

_current = [LIGHT]


def current():
    return _current[0]


def color(key, name=None):
    return PALETTES[name or _current[0]][key]


def fg():
    '''The colour of the axes, ticks and labels of the figure.'''
    return color('axes_fg')


def fig_bg():
    return color('fig_bg')


def axes_face(face_color):
    '''The background to draw a panel with, given its 'face_color' param.'''
    if face_color is None or str(face_color).lower() == LEGACY_AXES_FACE:
        return color('axes_bg')
    return face_color


####
#
# Choosing a theme
#
####

_SETTINGS = ('Iseult', 'Iseult')


def saved_theme():
    '''The theme to start with: $ISEULT_THEME, else the one last chosen.'''
    name = os.environ.get('ISEULT_THEME')
    if name not in THEMES:
        try:
            from PySide6 import QtCore
            name = QtCore.QSettings(*_SETTINGS).value('theme', LIGHT)
        except Exception:
            name = LIGHT
    return name if name in THEMES else LIGHT


def save_theme(name):
    try:
        from PySide6 import QtCore
        QtCore.QSettings(*_SETTINGS).setValue('theme', name)
    except Exception:
        pass


####
#
# The figure
#
####

def mpl_params(name=None, minor_ticks=False):
    '''The matplotlib rcParams of a theme: a classic publication look, with
    ticks on all four sides pointing in and thin spines.

    Minor ticks are off unless asked for: they add about half again to the
    time it takes to draw a figure, which is felt on every step of playback.
    Figures rendered in batch (oengus) have them.'''
    pal = PALETTES[name or _current[0]]
    fg_color = pal['axes_fg']
    params = {
        'mathtext.fontset': 'stix',
        'font.family': 'STIXGeneral',

        'axes.linewidth': 0.8,
        'axes.edgecolor': fg_color,
        'axes.labelcolor': fg_color,
        'axes.facecolor': pal['axes_bg'],
        'axes.titlecolor': fg_color,
        'axes.labelpad': 3.0,
        'text.color': fg_color,

        'figure.facecolor': pal['fig_bg'],
        'figure.edgecolor': pal['fig_bg'],
        'savefig.facecolor': pal['fig_bg'],
        'savefig.edgecolor': pal['fig_bg'],
        'figure.titlesize': 15,

        'lines.linewidth': 1.4,
        'lines.solid_capstyle': 'round',

        'legend.edgecolor': pal['border'],
        'legend.labelcolor': fg_color,
    }
    for ax in ('xtick', 'ytick'):
        params.update({
            ax + '.direction': 'in',
            ax + '.color': fg_color,
            ax + '.labelcolor': fg_color,
            ax + '.major.size': 4.5,
            ax + '.minor.size': 2.5,
            ax + '.major.width': 0.8,
            ax + '.minor.width': 0.6,
            ax + '.major.pad': 4.5,
            ax + '.minor.visible': minor_ticks,
        })
    params.update({'xtick.top': True, 'ytick.right': True})
    return params


def apply_mpl(name=None, minor_ticks=False):
    matplotlib.rcParams.update(mpl_params(name, minor_ticks))


def style_colorbars(cbar_axes):
    '''Colorbars are axes holding an image of the colormap. Their ticks point
    out, so they never cover the colours, and they have no minor ticks.'''
    for ax in cbar_axes:
        ax.minorticks_off()
        ax.tick_params(which='both', direction='out', color=fg(), labelcolor=fg())
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
            spine.set_edgecolor(fg())


####
#
# The window
#
####

def qt_palette(name=None):
    from PySide6 import QtGui
    pal = PALETTES[name or _current[0]]
    c = QtGui.QColor
    p = QtGui.QPalette()
    roles = QtGui.QPalette.ColorRole
    for role, key in [(roles.Window, 'window'), (roles.WindowText, 'text'),
                      (roles.Base, 'surface'), (roles.AlternateBase, 'surface_alt'),
                      (roles.Text, 'text'), (roles.Button, 'surface'),
                      (roles.ButtonText, 'text'), (roles.ToolTipBase, 'surface'),
                      (roles.ToolTipText, 'text'), (roles.PlaceholderText, 'muted'),
                      (roles.Highlight, 'accent'), (roles.HighlightedText, 'accent_text'),
                      (roles.Link, 'accent'), (roles.Light, 'surface'),
                      (roles.Midlight, 'surface_alt'), (roles.Mid, 'border'),
                      (roles.Dark, 'border'), (roles.Shadow, 'border')]:
        p.setColor(role, c(pal[key]))
    p.setColor(roles.BrightText, c('#ffffff'))
    disabled = QtGui.QPalette.ColorGroup.Disabled
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        p.setColor(disabled, role, c(pal['muted']))
    return p


_QSS = '''
QMainWindow, QDialog {{ background: {window}; }}
QToolTip {{
    color: {text}; background: {surface}; border: 1px solid {border};
    padding: 4px 6px;
}}

QMenuBar {{ background: {window}; border-bottom: 1px solid {border}; padding: 2px 4px; }}
QMenuBar::item {{ padding: 4px 10px; border-radius: 4px; background: transparent; }}
QMenuBar::item:selected {{ background: {hover}; }}
QMenu {{ background: {surface}; border: 1px solid {border}; padding: 4px; }}
QMenu::item {{ padding: 5px 24px 5px 20px; border-radius: 4px; }}
QMenu::item:selected {{ background: {accent}; color: {accent_text}; }}
QMenu::separator {{ height: 1px; background: {border}; margin: 4px 8px; }}

QToolBar {{ background: {window}; border: none; spacing: 3px; padding: 3px 6px; }}
QToolBar::separator {{ background: {border}; width: 1px; margin: 5px 6px; }}
QToolButton {{
    color: {text}; background: transparent; border: 1px solid transparent;
    border-radius: 5px; padding: 3px 7px;
}}
QToolButton:hover {{ background: {hover}; border-color: {border}; }}
QToolButton:pressed {{ background: {border}; }}
QToolButton:checked {{ background: {accent_soft}; border-color: {accent}; }}

QPushButton {{
    color: {text}; background: {surface}; border: 1px solid {border};
    border-radius: 5px; padding: 4px 12px; min-height: 18px;
}}
QPushButton:hover {{ background: {hover}; }}
QPushButton:pressed {{ background: {border}; }}
QPushButton:default {{ border-color: {accent}; }}
QPushButton:disabled {{ color: {muted}; }}

QSlider::groove:horizontal {{ height: 4px; background: {border}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {surface}; border: 2px solid {accent};
    width: 10px; height: 10px; margin: -5px 0; border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{ background: {accent}; }}

QTabWidget::pane {{ border: none; border-top: 1px solid {border}; }}
QTabBar::tab {{
    color: {muted}; background: transparent; padding: 6px 12px;
    border: none; border-bottom: 2px solid transparent;
}}
QTabBar::tab:hover {{ color: {text}; }}
QTabBar::tab:selected {{ color: {text}; border-bottom: 2px solid {accent}; }}

QGroupBox {{
    border: 1px solid {border}; border-radius: 6px;
    margin-top: 14px; padding: 8px 6px 6px 6px;
}}
QGroupBox::title {{
    subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {muted};
}}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {border}; border-radius: 4px; min-height: 24px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: {muted}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QCheckBox, QRadioButton {{ spacing: 6px; }}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 14px; height: 14px; background: {surface}; border: 1px solid {muted};
}}
QCheckBox::indicator {{ border-radius: 3px; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {accent}; }}
QCheckBox::indicator:checked {{
    background: {accent}; border-color: {accent}; image: url({asset_check});
}}
QRadioButton::indicator:checked {{
    background: {surface}; border-color: {accent}; image: url({asset_dot});
}}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{ border-color: {border}; }}
QTabBar::close-button {{ image: url({asset_close}); subcontrol-position: right; margin: 2px; }}
QTabBar::close-button:hover {{ image: url({asset_close_hover}); }}

QStatusBar {{ background: {window}; color: {muted}; }}
QLabel#SettingsHint {{ color: {muted}; padding: 24px; }}
QLabel[hint="true"] {{ color: {muted}; }}
'''


def _write_assets(name):
    '''The few images the stylesheet needs (a check mark, a radio dot, a
    close cross), drawn in the theme's colours. Qt stylesheets can only take
    images from files, so they are written to a cache folder.'''
    import tempfile
    from PySide6 import QtCore, QtGui
    from PySide6.QtCore import Qt
    pal = PALETTES[name]
    folder = os.path.join(tempfile.gettempdir(), 'iseult-theme-%s' % os.getuid(), name)
    os.makedirs(folder, exist_ok=True)

    def draw(fname, paint, size=14, ratio=3):
        pix = QtGui.QPixmap(size * ratio, size * ratio)
        pix.fill(Qt.transparent)
        p = QtGui.QPainter(pix)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.scale(ratio, ratio)
        paint(p, float(size))
        p.end()
        path = os.path.join(folder, fname)
        pix.save(path, 'PNG')
        return path.replace(os.sep, '/')

    def pen(color, width):
        pn = QtGui.QPen(QtGui.QColor(color), width)
        pn.setCapStyle(Qt.RoundCap)
        pn.setJoinStyle(Qt.RoundJoin)
        return pn

    def check(p, s):
        p.setPen(pen(pal['accent_text'], 1.8))
        p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(s * .24, s * .52),
                                        QtCore.QPointF(s * .43, s * .70),
                                        QtCore.QPointF(s * .76, s * .32)]))

    def dot(p, s):
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(pal['accent']))
        p.drawEllipse(QtCore.QPointF(s / 2, s / 2), s * .26, s * .26)

    def cross(color):
        def paint(p, s):
            p.setPen(pen(color, 1.4))
            p.drawLine(QtCore.QPointF(s * .3, s * .3), QtCore.QPointF(s * .7, s * .7))
            p.drawLine(QtCore.QPointF(s * .7, s * .3), QtCore.QPointF(s * .3, s * .7))
        return paint

    return {'asset_check': draw('check.png', check),
            'asset_dot': draw('dot.png', dot),
            'asset_close': draw('close.png', cross(pal['muted'])),
            'asset_close_hover': draw('close_hover.png', cross(pal['text']))}


def stylesheet(name=None):
    name = name or _current[0]
    return _QSS.format(**PALETTES[name], **_write_assets(name))


def ui_font():
    from PySide6 import QtGui
    families = set(QtGui.QFontDatabase.families())
    for family in ('Inter', 'Source Sans 3', 'Source Sans Pro', 'Cantarell',
                   'Noto Sans', 'DejaVu Sans'):
        if family in families:
            font = QtGui.QFont(family)
            font.setPointSizeF(10.5 if family.startswith('Source Sans') else 10)
            return font
    return None


def install(qapp, name=None):
    '''Make `name` (default: the saved theme) the current theme, and give the
    application its palette, stylesheet and font.'''
    name = name or saved_theme()
    _current[0] = name
    apply_mpl(name)
    qapp.setStyle('Fusion')
    qapp.setPalette(qt_palette(name))
    font = ui_font()
    if font is not None:
        qapp.setFont(font)
    qapp.setStyleSheet(stylesheet(name))


####
#
# Icons
#
####

def icon(kind, size=20):
    '''A flat icon in the theme's text colour, so it reads on either theme.
    `kind` is one of play, pause, back, forward, reload, loop, record,
    settings.'''
    from PySide6 import QtCore, QtGui
    from PySide6.QtCore import Qt
    ratio = 2
    pix = QtGui.QPixmap(size * ratio, size * ratio)
    pix.fill(Qt.transparent)
    pix.setDevicePixelRatio(ratio)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    ink = QtGui.QColor(color('text'))
    p.setPen(Qt.NoPen)
    p.setBrush(ink)
    s = float(size)

    def tri(x0, pointing_right=True, w=0.34, h=0.56):
        top, bottom = s * (1 - h) / 2, s * (1 + h) / 2
        if pointing_right:
            pts = [(x0, top), (x0 + s * w, s / 2), (x0, bottom)]
        else:
            pts = [(x0 + s * w, top), (x0, s / 2), (x0 + s * w, bottom)]
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(*pt) for pt in pts]))

    if kind == 'play':
        tri(s * 0.32, True, w=0.44, h=0.6)
    elif kind == 'pause':
        for x in (0.28, 0.56):
            p.drawRoundedRect(QtCore.QRectF(s * x, s * 0.22, s * 0.16, s * 0.56), 1.2, 1.2)
    elif kind == 'forward':
        tri(s * 0.16, True)
        tri(s * 0.48, True)
    elif kind == 'back':
        tri(s * 0.18, False)
        tri(s * 0.50, False)
    elif kind == 'reload':
        pen = QtGui.QPen(ink, s * 0.11)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        rect = QtCore.QRectF(s * 0.22, s * 0.22, s * 0.56, s * 0.56)
        p.drawArc(rect, 90 * 16, 280 * 16)
        p.setPen(Qt.NoPen)
        p.setBrush(ink)
        head = [(s * 0.50, s * 0.06), (s * 0.68, s * 0.22), (s * 0.50, s * 0.38)]
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(*pt) for pt in head]))
    elif kind == 'loop':
        # Two arrows chasing each other round a circle
        import math
        r, w = s * 0.29, s * 0.10
        pen = QtGui.QPen(ink, w)
        pen.setCapStyle(Qt.FlatCap)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        rect = QtCore.QRectF(s / 2 - r, s / 2 - r, 2 * r, 2 * r)
        for start_deg in (20, 200):
            p.drawArc(rect, start_deg * 16, 120 * 16)
        p.setPen(Qt.NoPen)
        p.setBrush(ink)
        for end_deg in (140, 320):
            t = math.radians(end_deg)
            px, py = s / 2 + r * math.cos(t), s / 2 - r * math.sin(t)
            tx, ty = -math.sin(t), -math.cos(t)   # onwards, anticlockwise
            nx, ny = math.cos(t), -math.sin(t)    # outwards
            h, b = s * 0.20, s * 0.15
            pts = [(px + tx * h, py + ty * h), (px + nx * b, py + ny * b), (px - nx * b, py - ny * b)]
            p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(*pt) for pt in pts]))
    elif kind == 'record':
        p.setBrush(QtGui.QColor('#e5484d'))
        p.drawEllipse(QtCore.QPointF(s / 2, s / 2), s * 0.26, s * 0.26)
    elif kind == 'settings':
        # A gear: teeth round a ring
        p.translate(s / 2, s / 2)
        for i in range(8):
            p.save()
            p.rotate(i * 45)
            p.drawRoundedRect(QtCore.QRectF(-s * 0.07, -s * 0.42, s * 0.14, s * 0.2), 1.0, 1.0)
            p.restore()
        ring = QtGui.QPainterPath()
        ring.addEllipse(QtCore.QPointF(0, 0), s * 0.29, s * 0.29)
        hole = QtGui.QPainterPath()
        hole.addEllipse(QtCore.QPointF(0, 0), s * 0.12, s * 0.12)
        p.drawPath(ring.subtracted(hole))
    p.end()
    return QtGui.QIcon(pix)
