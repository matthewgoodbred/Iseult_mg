'''Arrange mode: rearranging the panels on the grid with the mouse.

While it is on, a see-through widget lies over the figure's canvas and takes
every mouse event, so matplotlib (zoom, pan, clicking for settings) sees none
of them. On it:

* dragging a panel drops it on another cell: onto a panel the two trade
  places, onto an empty cell the panel moves there;
* dragging a panel's right or bottom edge, or its corner, spans it across
  more (empty) cells or fewer;
* right-clicking a panel or an empty cell offers the rest: removing a panel,
  adding one to an empty cell, changing its chart, adding rows and columns.

Nothing is redrawn while dragging, only this overlay; the figure is redrawn
once, when the panel is dropped. The layout rules themselves live in
panel_layout.
'''
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

# How close (in px) to a panel's right or bottom edge a press grabs that edge.
EDGE_GRAB_PX = 9

CHART_LABELS = {'PhasePlot': 'Phase plot',
                'EnergyPlot': 'Energy plot',
                'FieldsPlot': 'Fields',
                'DensityPlot': 'Density',
                'SpectraPlot': 'Spectra',
                'MagPlots': 'Magnetic angle',
                'FFTPlots': 'FFT',
                'TotalEnergyPlot': 'Total energy',
                'Moments': 'Moments',
                'OhmsLaw': "Ohm's law",
                'PressureBalance': 'Pressure balance'}


class ArrangeOverlay(QtWidgets.QWidget):

    def __init__(self, canvas, app):
        QtWidgets.QWidget.__init__(self, canvas)
        self.app = app
        self.canvas = canvas
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self._drag = None   # dict describing the drag in progress
        self._hover = None
        self.hide()
        canvas.installEventFilter(self)

    ####
    #
    # Geometry: grid cells in this widget's pixels
    #
    ####

    def eventFilter(self, obj, event):
        if obj is self.canvas and event.type() == QtCore.QEvent.Resize:
            self.setGeometry(self.canvas.rect())
        return False

    def _grid_edges(self):
        '''(row tops, row bottoms, col lefts, col rights) in widget pixels.'''
        app = self.app
        bottoms, tops, lefts, rights = app.gs0.get_grid_positions(app.f)
        w, h = self.width(), self.height()
        return ([(1 - t)*h for t in tops], [(1 - b)*h for b in bottoms],
                [l*w for l in lefts], [r*w for r in rights])

    def _cell_rect(self, i, j, h = 1, w = 1):
        tops, bottoms, lefts, rights = self._grid_edges()
        return QtCore.QRectF(QtCore.QPointF(lefts[j], tops[i]),
                             QtCore.QPointF(rights[j + w - 1], bottoms[i + h - 1]))

    def _cell_at(self, pos):
        '''The cell nearest pos; the gaps between cells go to the closer one.'''
        tops, bottoms, lefts, rights = self._grid_edges()

        def index(v, starts, ends):
            k = 0
            while k < len(starts) - 1 and v > (ends[k] + starts[k + 1])/2:
                k += 1
            return k
        return (index(pos.y(), tops, bottoms), index(pos.x(), lefts, rights))

    def _hit(self, pos):
        '''What a press at pos grabs: ('edge', anchor, (right, bottom)),
        ('panel', anchor, None), ('empty', cell, None).'''
        layout = self.app.PanelLayout()
        for anchor, (i, j, h, w) in layout.resolve().items():
            r = self._cell_rect(i, j, h, w)
            if not r.adjusted(-EDGE_GRAB_PX, -EDGE_GRAB_PX, EDGE_GRAB_PX, EDGE_GRAB_PX).contains(pos):
                continue
            right = abs(pos.x() - r.right()) <= EDGE_GRAB_PX and r.top() <= pos.y() <= r.bottom() + EDGE_GRAB_PX
            bottom = abs(pos.y() - r.bottom()) <= EDGE_GRAB_PX and r.left() <= pos.x() <= r.right() + EDGE_GRAB_PX
            if right or bottom:
                return ('edge', anchor, (right, bottom))
        cell = self._cell_at(pos)
        owner = layout.owner(cell)
        if owner is not None:
            return ('panel', owner, None)
        return ('empty', cell, None)

    ####
    #
    # Turning it on and off
    #
    ####

    def start(self):
        self.setGeometry(self.canvas.rect())
        self._drag = None
        self.show()
        self.raise_()
        self.setFocus()
        self.update()

    def stop(self):
        self._drag = None
        self.hide()
        self.unsetCursor()

    ####
    #
    # Mouse
    #
    ####

    def mousePressEvent(self, event):
        pos = event.position()
        if event.button() == Qt.RightButton:
            self._drag = None
            self._context_menu(pos, event.globalPosition().toPoint())
            return
        if event.button() != Qt.LeftButton:
            return
        kind, where, edges = self._hit(pos)
        if kind == 'empty':
            self._drag = None
            return
        self._drag = {'kind': kind, 'anchor': where, 'edges': edges,
                      'start': pos, 'result': None, 'target': None}
        self.setCursor(Qt.ClosedHandCursor if kind == 'panel' else self.cursor())
        self.update()

    def mouseMoveEvent(self, event):
        pos = event.position()
        drag = self._drag
        if drag is None:
            self._set_hover_cursor(pos)
            return
        layout = self.app.PanelLayout()
        cell = self._cell_at(pos)
        if drag['kind'] == 'panel':
            if (pos - drag['start']).manhattanLength() < 4:
                return
            drag['moved'] = True
            drag['target'] = cell
            drag['result'] = layout.move(drag['anchor'], cell)
        else:
            i, j, h, w = layout.rect(drag['anchor'])
            right, bottom = drag['edges']
            rs = max(1, cell[0] - i + 1) if bottom else h
            cs = max(1, cell[1] - j + 1) if right else w
            drag['span'] = (rs, cs)
            drag['result'] = layout.resize(drag['anchor'], rs, cs)
        self.update()

    def mouseReleaseEvent(self, event):
        drag, self._drag = self._drag, None
        self._set_hover_cursor(event.position())
        self.update()
        if drag is None or event.button() != Qt.LeftButton:
            return
        if drag['result'] is not None:
            self.app.ApplyLayout(drag['result'])

    def mouseDoubleClickEvent(self, event):
        kind, where, _ = self._hit(event.position())
        if kind == 'panel':
            self.app.SubPlotList[where[0]][where[1]].OpenSubplotSettings()
        elif kind == 'empty':
            self.app.ApplyLayout(self.app.PanelLayout().add(where))

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.app.SetArrangeMode(False)
        else:
            QtWidgets.QWidget.keyPressEvent(self, event)

    def leaveEvent(self, event):
        self._hover = None
        self.update()

    def _set_hover_cursor(self, pos):
        kind, where, edges = self._hit(pos)
        if kind == 'edge':
            right, bottom = edges
            self.setCursor(Qt.SizeFDiagCursor if right and bottom
                           else Qt.SizeHorCursor if right else Qt.SizeVerCursor)
        elif kind == 'panel':
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.PointingHandCursor)
        hover = (kind, where)
        if hover != self._hover:
            self._hover = hover
            self.update()

    ####
    #
    # Right-click menu
    #
    ####

    def _context_menu(self, pos, global_pos):
        app = self.app
        layout = app.PanelLayout()
        cell = self._cell_at(pos)
        owner = layout.owner(cell)
        menu = QtWidgets.QMenu(self)

        def act(text, slot, enabled = True):
            a = menu.addAction(text)
            a.setEnabled(enabled)
            a.triggered.connect(lambda checked = False: slot())
            return a

        if owner is not None:
            wrapper = app.SubPlotList[owner[0]][owner[1]]
            act('Settings…', wrapper.OpenSubplotSettings)
            change = menu.addMenu('Change chart to')
            for ctype, label in CHART_LABELS.items():
                a = change.addAction(label)
                a.setCheckable(True)
                a.setChecked(ctype == wrapper.chartType)
                a.triggered.connect(lambda checked = False, c = ctype: app.ChangePanelChart(owner, c))
            i, j, h, w = layout.rect(owner)
            act('Span a single cell', lambda: app.ApplyLayout(layout.resize(owner, 1, 1)), (h, w) != (1, 1))
            act('Remove panel', lambda: app.ApplyLayout(layout.remove(owner)), len(layout.anchors()) > 1)
        else:
            add = menu.addMenu('Add panel here')
            for ctype, label in CHART_LABELS.items():
                a = add.addAction(label)
                a.triggered.connect(lambda checked = False, c = ctype: app.AddPanel(cell, c))

        menu.addSeparator()
        rows, cols = app.MainParamDict['NumOfRows'], app.MainParamDict['NumOfCols']
        max_rows, max_cols = app.MainParamDict['MaxRows'], app.MainParamDict['MaxCols']
        act('Add a row', lambda: app.SetGridSize(rows + 1, cols), rows < max_rows)
        act('Add a column', lambda: app.SetGridSize(rows, cols + 1), cols < max_cols)
        act('Remove the last row', lambda: app.SetGridSize(rows - 1, cols), rows > 1)
        act('Remove the last column', lambda: app.SetGridSize(rows, cols - 1), cols > 1)
        menu.addSeparator()
        act('Fill empty cells with panels', lambda: app.ApplyLayout(layout.fill_empty()),
            len(layout.owner_map()) < rows*cols)
        act('Reset to a plain grid', lambda: app.ApplyLayout(layout.reset()),
            bool(layout.spans) or bool(layout.empty))
        menu.addSeparator()
        act('Done arranging', lambda: app.SetArrangeMode(False))
        menu.exec(global_pos)

    ####
    #
    # Painting
    #
    ####

    def paintEvent(self, event):
        app = self.app
        if getattr(app, 'gs0', None) is None:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        accent = pal.color(QtGui.QPalette.Highlight)
        layout = app.PanelLayout()
        panels = layout.resolve()
        owners = layout.owner_map()

        # Wash out the figure so the panel outlines stand out
        p.fillRect(self.rect(), QtGui.QColor(255, 255, 255, 110))

        # Empty cells
        dash = QtGui.QPen(QtGui.QColor(120, 120, 120), 1.2, Qt.DashLine)
        font = p.font()
        for i in range(layout.rows):
            for j in range(layout.cols):
                if (i, j) in owners:
                    continue
                r = self._cell_rect(i, j).adjusted(3, 3, -3, -3)
                hovered = self._hover == ('empty', (i, j)) and self._drag is None
                p.setPen(dash)
                p.setBrush(QtGui.QColor(accent.red(), accent.green(), accent.blue(), 35 if hovered else 0))
                p.drawRoundedRect(r, 6, 6)
                p.setPen(QtGui.QColor(110, 110, 110))
                p.drawText(r, Qt.AlignCenter, 'Empty\ndouble-click or right-click to add a panel')

        drag = self._drag
        dragging = drag is not None and (drag['kind'] != 'panel' or drag.get('moved'))
        # Panels
        for anchor, (i, j, h, w) in panels.items():
            r = self._cell_rect(i, j, h, w).adjusted(3, 3, -3, -3)
            is_dragged = dragging and drag['anchor'] == anchor
            fill = QtGui.QColor(accent)
            fill.setAlpha(25 if not is_dragged else 70)
            p.setBrush(fill)
            pen = QtGui.QPen(accent, 2.5 if self._hover == ('panel', anchor) or is_dragged else 1.5)
            p.setPen(pen)
            p.drawRoundedRect(r, 6, 6)
            # Label
            wrapper = app.SubPlotList[anchor[0]][anchor[1]]
            label = CHART_LABELS.get(wrapper.chartType, wrapper.chartType)
            if (h, w) != (1, 1):
                label += f'   {h}×{w}'
            bold = QtGui.QFont(font)
            bold.setBold(True)
            p.setFont(bold)
            fm = QtGui.QFontMetrics(bold)
            tag = QtCore.QRectF(r.left() + 6, r.top() + 6, fm.horizontalAdvance(label) + 14, fm.height() + 6)
            p.setPen(Qt.NoPen)
            p.setBrush(accent)
            p.drawRoundedRect(tag, 4, 4)
            p.setPen(pal.color(QtGui.QPalette.HighlightedText))
            p.drawText(tag, Qt.AlignCenter, label)
            p.setFont(font)
            # Edge grips
            p.setPen(Qt.NoPen)
            p.setBrush(accent)
            p.drawRoundedRect(QtCore.QRectF(r.right() - 3, r.center().y() - 14, 6, 28), 3, 3)
            p.drawRoundedRect(QtCore.QRectF(r.center().x() - 14, r.bottom() - 3, 28, 6), 3, 3)
            p.drawRoundedRect(QtCore.QRectF(r.right() - 7, r.bottom() - 7, 10, 10), 3, 3)

        # Where a drag would put things
        if dragging:
            ok = drag['result'] is not None
            colour = QtGui.QColor(40, 160, 70) if ok else QtGui.QColor(200, 50, 50)
            fill = QtGui.QColor(colour)
            fill.setAlpha(60)
            p.setPen(QtGui.QPen(colour, 3))
            p.setBrush(fill)
            if drag['kind'] == 'panel' and drag['target'] is not None:
                if ok:
                    new, moves = drag['result']
                    dest = moves[drag['anchor']]
                    i, j, h, w = new.rect(dest)
                    p.drawRoundedRect(self._cell_rect(i, j, h, w).adjusted(3, 3, -3, -3), 6, 6)
                    other = moves.get(dest) if dest != drag['anchor'] else None
                    if other is not None and dest in panels:
                        # A swap: show where the other panel ends up too
                        i, j, h, w = new.rect(other)
                        p.setPen(QtGui.QPen(colour, 2, Qt.DashLine))
                        p.setBrush(Qt.NoBrush)
                        p.drawRoundedRect(self._cell_rect(i, j, h, w).adjusted(3, 3, -3, -3), 6, 6)
                elif drag['target'] not in owners or owners[drag['target']] != drag['anchor']:
                    t = drag['target']
                    p.drawRoundedRect(self._cell_rect(*t).adjusted(3, 3, -3, -3), 6, 6)
            elif drag['kind'] == 'edge':
                i, j, _h, _w = panels[drag['anchor']]
                rs, cs = drag.get('span', (_h, _w))
                rs = min(rs, layout.rows - i)
                cs = min(cs, layout.cols - j)
                p.drawRoundedRect(self._cell_rect(i, j, rs, cs).adjusted(3, 3, -3, -3), 6, 6)

        # What to do
        hint = ('Drag a panel onto another to swap them, or onto an empty cell to move it  ·  '
                'drag its right/bottom edge to span cells  ·  right-click for more  ·  Esc when done')
        fm = QtGui.QFontMetrics(font)
        text_w = min(fm.horizontalAdvance(hint) + 24, self.width() - 16)
        banner = QtCore.QRectF((self.width() - text_w)/2, 6, text_w, fm.height() + 10)
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(30, 30, 30, 200))
        p.drawRoundedRect(banner, 6, 6)
        p.setPen(QtGui.QColor(255, 255, 255))
        p.drawText(banner, Qt.AlignCenter, fm.elidedText(hint, Qt.ElideRight, int(text_w) - 16))
        p.end()
