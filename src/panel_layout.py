'''Where each panel sits on Iseult's grid.

The figure is divided into NumOfRows x NumOfCols cells. Every cell is in one
of three states:

* the anchor (top-left cell) of a panel, which may span several cells,
* covered by the span of a panel anchored elsewhere, or
* empty, i.e. explicitly left blank by the user.

Only the spans that are not 1x1 and the empty cells are stored; any other
cell is the anchor of a 1x1 panel. That keeps the default of a full grid of
single-cell panels free, and means rows or columns added to the grid later
fill with panels just as they always have.

The panels themselves (SubPlotWrapper) are kept by MainApp in SubPlotList at
their anchor cell, so the operations here also say which slots of that list
have to trade places, as `slot_moves`, a {from_cell: to_cell} dict.

This module knows nothing about Qt or matplotlib so it can be tested alone.
'''


def _cell(c):
    return (int(c[0]), int(c[1]))


class PanelLayout:

    def __init__(self, rows, cols, spans = None, empty = None):
        self.rows = int(rows)
        self.cols = int(cols)
        self.spans = {_cell(k): (max(1, int(v[0])), max(1, int(v[1])))
                      for k, v in (spans or {}).items()}
        self.spans = {k: v for k, v in self.spans.items() if v != (1, 1)}
        self.empty = {_cell(c) for c in (empty or [])}

    ####
    #
    # Storing in MainParamDict (and so in the saved yaml views)
    #
    ####

    @classmethod
    def from_params(cls, params):
        spans = {}
        for key, val in (params.get('PanelSpans') or {}).items():
            try:
                i, j = (int(s) for s in str(key).split('_'))
                spans[(i, j)] = (int(val[0]), int(val[1]))
            except (ValueError, TypeError, IndexError):
                continue
        empty = []
        for c in (params.get('EmptyCells') or []):
            try:
                empty.append(_cell(c))
            except (ValueError, TypeError, IndexError):
                continue
        return cls(params['NumOfRows'], params['NumOfCols'], spans, empty)

    def to_params(self, params):
        params['PanelSpans'] = {f'{i}_{j}': [rs, cs] for (i, j), (rs, cs) in sorted(self.spans.items())}
        params['EmptyCells'] = [[i, j] for (i, j) in sorted(self.empty)]

    def copy(self):
        return PanelLayout(self.rows, self.cols, dict(self.spans), set(self.empty))

    ####
    #
    # Reading the layout
    #
    ####

    def resolve(self):
        '''{anchor: (row, col, rowspan, colspan)} for every panel shown.

        Spans are clipped to the grid, and to whatever panels earlier in
        reading order already claim, so the panels never overlap whatever was
        stored (e.g. after the grid was made smaller).'''
        claimed = set()
        panels = {}
        for i in range(self.rows):
            for j in range(self.cols):
                if (i, j) in claimed or (i, j) in self.empty:
                    continue
                rs, cs = self.spans.get((i, j), (1, 1))
                rs = min(rs, self.rows - i)
                cs = min(cs, self.cols - j)
                # Widest run of free cells along the anchor's row...
                w = 1
                while w < cs and (i, j + w) not in claimed:
                    w += 1
                # ...then as many rows as are free across all of it.
                h = 1
                while h < rs and all((i + h, j + d) not in claimed for d in range(w)):
                    h += 1
                for a in range(h):
                    for b in range(w):
                        claimed.add((i + a, j + b))
                panels[(i, j)] = (i, j, h, w)
        return panels

    def anchors(self):
        '''The anchor cells of the panels shown, in reading order.'''
        return list(self.resolve().keys())

    def owner_map(self):
        '''{cell: anchor} for every cell covered by a panel.'''
        owners = {}
        for anchor, (i, j, h, w) in self.resolve().items():
            for a in range(h):
                for b in range(w):
                    owners[(i + a, j + b)] = anchor
        return owners

    def owner(self, cell):
        return self.owner_map().get(_cell(cell))

    def rect(self, anchor):
        return self.resolve().get(_cell(anchor))

    def is_empty(self, cell):
        cell = _cell(cell)
        return 0 <= cell[0] < self.rows and 0 <= cell[1] < self.cols and cell not in self.owner_map()

    ####
    #
    # Changing it. Every operation returns a new layout, plus the slot moves,
    # or None if the change cannot be made. The layout itself is left alone.
    #
    ####

    def _normalized(self):
        '''Write out the resolved state so that every cell is explicitly an
        anchor, covered or empty. After this, freeing a cell has to mark it
        empty or it would turn into a new panel.'''
        new = PanelLayout(self.rows, self.cols)
        panels = self.resolve()
        new.spans = {a: (h, w) for a, (_i, _j, h, w) in panels.items() if (h, w) != (1, 1)}
        owners = self.owner_map()
        new.empty = {(i, j) for i in range(self.rows) for j in range(self.cols) if (i, j) not in owners}
        return new

    def _place(self, anchor, rs, cs):
        '''Claim the rect for a panel at anchor, which the caller has checked
        holds only empty cells or cells of the panel itself.'''
        if (rs, cs) == (1, 1):
            self.spans.pop(anchor, None)
        else:
            self.spans[anchor] = (rs, cs)
        for a in range(rs):
            for b in range(cs):
                c = (anchor[0] + a, anchor[1] + b)
                self.empty.discard(c)
                if c != anchor:
                    self.spans.pop(c, None)

    def _free(self, anchor):
        '''Mark every cell of the panel at anchor empty.'''
        i, j, h, w = self.resolve()[anchor]
        self.spans.pop(anchor, None)
        for a in range(h):
            for b in range(w):
                self.empty.add((i + a, j + b))

    def _fits(self, anchor, rs, cs, owners, me):
        if anchor[0] + rs > self.rows or anchor[1] + cs > self.cols:
            return False
        return all(owners.get((anchor[0] + a, anchor[1] + b)) in (None, me)
                   for a in range(rs) for b in range(cs))

    def move(self, src, dst):
        '''Drop the panel anchored at src onto the cell dst.

        Onto another panel, the two panels trade places, each taking the
        other's area. Onto an empty cell, the panel is anchored there and
        keeps as much of its span as fits in the empty cells (and its own).
        Returns (layout, slot_moves) or None.'''
        src, dst = _cell(src), _cell(dst)
        if not (0 <= dst[0] < self.rows and 0 <= dst[1] < self.cols):
            return None
        owners = self.owner_map()
        if owners.get(src) != src:
            return None
        target = owners.get(dst)
        if target == src:
            return None
        if target is not None:
            # The areas stay put and the panels trade them, so only the slots move.
            return self.copy(), {src: target, target: src}

        _i, _j, h, w = self.resolve()[src]
        # Keep the largest part of the span that fits, preferring area.
        best = None
        for rs in range(h, 0, -1):
            for cs in range(w, 0, -1):
                if self._fits(dst, rs, cs, owners, src) and (best is None or rs*cs > best[0]*best[1]):
                    best = (rs, cs)
        if best is None:
            return None
        new = self._normalized()
        new._free(src)
        new._place(dst, *best)
        # The panel that was idle in dst's slot goes to the slot left behind.
        return new, {src: dst, dst: src}

    def resize(self, anchor, rowspan, colspan):
        '''Give the panel at anchor a new span, which may only take in empty
        cells. Cells it gives up become empty. Returns (layout, {}) or None.'''
        anchor = _cell(anchor)
        rowspan, colspan = max(1, int(rowspan)), max(1, int(colspan))
        owners = self.owner_map()
        if owners.get(anchor) != anchor:
            return None
        if not self._fits(anchor, rowspan, colspan, owners, anchor):
            return None
        _i, _j, h, w = self.resolve()[anchor]
        if (h, w) == (rowspan, colspan):
            return None
        new = self._normalized()
        new._free(anchor)
        new._place(anchor, rowspan, colspan)
        return new, {}

    def remove(self, anchor):
        '''Take the panel at anchor off the grid, leaving its cells empty.'''
        anchor = _cell(anchor)
        if self.owner(anchor) != anchor:
            return None
        new = self._normalized()
        new._free(anchor)
        return new, {}

    def add(self, cell):
        '''Put a 1x1 panel into the empty cell.'''
        cell = _cell(cell)
        if not self.is_empty(cell):
            return None
        new = self._normalized()
        new._place(cell, 1, 1)
        return new, {}

    def fill_empty(self):
        '''Put a 1x1 panel into every empty cell.'''
        new = self._normalized()
        if not new.empty:
            return None
        new.empty = set()
        return new, {}

    def reset(self):
        '''Back to a full grid of 1x1 panels.'''
        if not self.spans and not self.empty:
            return None
        return PanelLayout(self.rows, self.cols), {}
