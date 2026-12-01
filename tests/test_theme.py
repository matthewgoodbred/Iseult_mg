import matplotlib
import pytest

import theme


@pytest.fixture(autouse=True)
def restore_rcparams():
    saved = dict(matplotlib.rcParams)
    current = theme.current()
    yield
    matplotlib.rcParams.update(saved)
    theme._current[0] = current


@pytest.mark.parametrize('name', theme.THEMES)
def test_mpl_params_are_valid_rcparams(name):
    # rcParams validates every key and value as it is set
    theme.apply_mpl(name)
    assert matplotlib.rcParams['xtick.direction'] == 'in'
    assert matplotlib.colors.same_color(matplotlib.rcParams['axes.labelcolor'],
                                        theme.PALETTES[name]['axes_fg'])


def test_palettes_have_the_same_keys():
    assert set(theme.PALETTES[theme.LIGHT]) == set(theme.PALETTES[theme.DARK])


def test_legacy_face_color_follows_the_theme():
    for name in theme.THEMES:
        theme._current[0] = name
        assert theme.axes_face('gainsboro') == theme.PALETTES[name]['axes_bg']
        assert theme.axes_face('Gainsboro') == theme.PALETTES[name]['axes_bg']
        # A colour the user chose is kept
        assert theme.axes_face('#123456') == '#123456'


def test_env_var_chooses_theme(monkeypatch):
    monkeypatch.setenv('ISEULT_THEME', 'dark')
    assert theme.saved_theme() == 'dark'


def test_colorbars_ticks_point_out():
    from matplotlib.figure import Figure
    theme.apply_mpl(theme.LIGHT)
    fig = Figure()
    ax = fig.add_subplot()
    theme.style_colorbars([ax])
    assert ax.yaxis.get_major_ticks()[0]._tickdir == 'out'
    assert len(ax.yaxis.get_minorticklocs()) == 0
