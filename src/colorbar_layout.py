'''Where the panels and their colorbars sit in their grid cells.

A panel's colorbar used to be given a fixed slice of its grid cell. That
went wrong in two ways: an image locked to 'Aspect = 1' shrinks inside its
cell, leaving the colorbar hanging far above and below it; and long tick
labels (or a colorbar label) ran off the right of the figure, or into the
panel next door.

Now every colorbar is placed against the box its panel is actually drawn
in, and before that every panel is made narrower by just enough to leave
room for the widest colorbar's labels. All panels are narrowed by the same
amount, so panels showing the same coordinate keep the same scale.

Everything is measured in display pixels and returned in figure fractions.
'''
from matplotlib.transforms import Bbox

GAP_PX = 5    # between a panel and its colorbar
EDGE_PX = 4   # kept clear at the edge of the figure


def fig_size_px(fig):
    width, height = fig.get_size_inches() * fig.dpi
    return float(width), float(height)


def right_limit(grid_lefts, last_col, column_starts, fig_width_px):
    '''The figure fraction that labels on the right of a panel whose grid cell
    ends at column `last_col` must stay left of: just short of where the
    labels of the panels in the next column begin, or the right edge of the
    figure for the last column.

    column_starts maps a grid column to the leftmost figure fraction any
    panel starting in it reaches with its tick labels and axis label.'''
    margin = EDGE_PX / fig_width_px
    nxt = last_col + 1
    if nxt >= len(grid_lefts):
        return 1.0 - margin
    if nxt in column_starts:
        return column_starts[nxt] - margin
    return grid_lefts[nxt] - margin


def left_overflow(ax, renderer):
    '''How far, in pixels, the tick labels and label of the vertical axis of
    `ax` reach to the left of its box.'''
    tight = ax.yaxis.get_tightbbox(renderer)
    if tight is None:
        return 0.0
    return max(0.0, ax.get_window_extent(renderer).x0 - tight.x0)


def label_overflow(cax, renderer, vertical):
    '''How far, in pixels, the ticks and labels of colorbar `cax` reach past
    its box: to the right of a vertical colorbar, below a horizontal one.'''
    axis = cax.yaxis if vertical else cax.xaxis
    tight = axis.get_tightbbox(renderer)
    if tight is None:
        return 0.0
    box = cax.get_window_extent(renderer)
    if vertical:
        return max(0.0, tight.x1 - box.x1)
    return max(0.0, box.y0 - tight.y0)


def thickness(cax, fig, vertical):
    '''The colorbar's thickness as a figure fraction: the width (or height) of
    the slice of the cell set aside for it by the 'CbarExtent' settings.'''
    spec = cax.get_subplotspec()
    box = spec.get_position(fig) if spec is not None else cax.get_position()
    return box.width if vertical else box.height


def colorbar_reserve(fig, renderer, entries):
    '''How much narrower (figure fraction) every panel must be for each
    vertical colorbar and its labels to fit before its limit.

    entries: (panel_box, cax, limit) for each panel with a vertical colorbar
    shown, panel_box being the Bbox the panel would have at full width and
    limit the figure fraction from right_limit.'''
    width_px, _ = fig_size_px(fig)
    reserve_px = 0.0
    for box, cax, limit in entries:
        need = GAP_PX + thickness(cax, fig, True) * width_px \
            + label_overflow(cax, renderer, True)
        room = (limit - box.x1) * width_px
        reserve_px = max(reserve_px, need - room)
    if not entries:
        return 0.0
    # Never squeeze a panel to less than half its width
    narrowest = min(box.width for box, _, _ in entries)
    return min(reserve_px / width_px, narrowest / 2.0)


def shrink_right(box, reserve):
    return Bbox.from_extents(box.x0, box.y0, box.x1 - reserve, box.y1)


def place_colorbar(ax, cax, vertical, fig, labels_px=0.0):
    '''Put colorbar `cax` flush against the box `ax` is drawn in: to its right
    and the same height when vertical, above it and the same width when
    horizontal. A horizontal colorbar's labels are below it, so it sits
    `labels_px` (from label_overflow) higher.'''
    width_px, height_px = fig_size_px(fig)
    ax.apply_aspect()
    box = ax.get_position(original=False)
    size = thickness(cax, fig, vertical)
    if vertical:
        x0 = box.x1 + GAP_PX / width_px
        cax.set_position([x0, box.y0, size, box.height])
    else:
        y0 = box.y1 + (GAP_PX + labels_px) / height_px
        cax.set_position([box.x0, y0, box.width, size])
