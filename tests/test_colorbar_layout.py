import numpy as np
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import colorbar_layout as cl


def panel(fig, cell, vertical=True, label=None, values=(0, 1), aspect='auto'):
    '''A panel drawn the way Iseult does: an image axes and an axes holding the
    colormap, each given a slice of a 100x100 grid over the cell.'''
    gs = gridspec.GridSpecFromSubplotSpec(100, 100, subplot_spec=cell)
    ax = fig.add_subplot(gs[4:90, 0:92])
    ax.imshow(np.random.default_rng(0).random((20, 80)), aspect=aspect)
    cax = fig.add_subplot(gs[4:90, 94:97] if vertical else gs[0:4, 0:92])
    cax.imshow(np.linspace(0, 1, 64)[:, None], aspect='auto', extent=[0, 1, *values])
    if vertical:
        cax.tick_params(left=False, labelleft=False, right=True, labelright=True,
                        bottom=False, labelbottom=False)
        if label:
            cax.yaxis.set_label_position('right')
            cax.set_ylabel(label, labelpad=15, rotation=-90)
    return ax, cax


def setup(values=(0, 1), label=None, aspect='auto'):
    fig = Figure(figsize=(8, 3), dpi=100)
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.06, right=0.95, wspace=0.23)
    gs0 = gridspec.GridSpec(1, 2, figure=fig)
    panels = [panel(fig, gs0[0, j], label=label, values=values, aspect=aspect) for j in range(2)]
    return fig, gs0, panels, fig.canvas.get_renderer()


def reserve_for(fig, gs0, panels, renderer):
    _, _, lefts, _ = gs0.get_grid_positions(fig)
    width_px, _ = cl.fig_size_px(fig)
    starts = {1: panels[1][0].get_subplotspec().get_position(fig).x0
                 - cl.left_overflow(panels[1][0], renderer) / width_px}
    entries = [(ax.get_subplotspec().get_position(fig), cax,
                cl.right_limit(lefts, j, starts, width_px))
               for j, (ax, cax) in enumerate(panels)]
    return cl.colorbar_reserve(fig, renderer, entries)


def lay_out(fig, panels, reserve):
    for ax, cax in panels:
        ax.set_position(cl.shrink_right(ax.get_subplotspec().get_position(fig), reserve))
        cl.place_colorbar(ax, cax, True, fig)


def test_short_labels_need_no_room():
    fig, gs0, panels, r = setup()
    assert reserve_for(fig, gs0, panels, r) == 0


def test_long_labels_stay_on_the_figure_and_off_the_next_panel():
    fig, gs0, panels, r = setup(values=(-123456.0, 987654.0), label='a long colorbar label')
    reserve = reserve_for(fig, gs0, panels, r)
    assert reserve > 0
    lay_out(fig, panels, reserve)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    width_px = fig.get_size_inches()[0] * fig.dpi
    (ax0, cax0), (ax1, cax1) = panels
    assert cax1.get_tightbbox(r).x1 <= width_px
    assert cax0.get_tightbbox(r).x1 <= ax1.yaxis.get_tightbbox(r).x0 + 1


def test_colorbar_sits_flush_against_an_aspect_locked_image():
    fig, gs0, panels, r = setup(aspect='equal')
    lay_out(fig, panels, 0.0)
    for ax, cax in panels:
        box, cbox = ax.get_position(original=False), cax.get_position()
        width_px = fig.get_size_inches()[0] * fig.dpi
        assert np.isclose(cbox.x0, box.x1 + cl.GAP_PX / width_px)
        assert np.isclose(cbox.y0, box.y0) and np.isclose(cbox.height, box.height)


def test_right_limit():
    lefts, width = [0.1, 0.6], 1000.0
    assert cl.right_limit(lefts, 1, {}, width) == 1 - cl.EDGE_PX / width
    assert cl.right_limit(lefts, 0, {1: 0.55}, width) == 0.55 - cl.EDGE_PX / width
    assert cl.right_limit(lefts, 0, {}, width) == 0.6 - cl.EDGE_PX / width
