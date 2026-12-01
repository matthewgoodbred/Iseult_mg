from panel_layout import PanelLayout


def test_default_is_full_grid_of_single_cells():
    lay = PanelLayout(2, 3)
    assert lay.anchors() == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    assert all(r[2:] == (1, 1) for r in lay.resolve().values())


def test_span_covers_cells_and_owner_map():
    lay = PanelLayout(2, 2, spans={(0, 0): (2, 1)})
    assert lay.anchors() == [(0, 0), (0, 1), (1, 1)]
    assert lay.owner((1, 0)) == (0, 0)


def test_spans_are_clipped_to_grid_and_never_overlap():
    lay = PanelLayout(2, 2, spans={(0, 1): (3, 3), (0, 0): (2, 2)})
    # (0,0) is resolved first and takes the whole 2x2 grid
    assert lay.resolve() == {(0, 0): (0, 0, 2, 2)}
    lay = PanelLayout(1, 2, spans={(0, 0): (1, 5)})
    assert lay.resolve() == {(0, 0): (0, 0, 1, 2)}


def test_swap_onto_other_panel_trades_slots_only():
    lay = PanelLayout(2, 2, spans={(0, 0): (1, 2)})
    new, moves = lay.move((1, 1), (0, 1))
    assert moves == {(1, 1): (0, 0), (0, 0): (1, 1)}
    assert new.resolve() == lay.resolve()


def test_move_into_empty_cell_keeps_span_that_fits():
    lay = PanelLayout(2, 3, spans={(0, 0): (2, 1)}, empty=[(0, 2), (1, 2)])
    new, moves = lay.move((0, 0), (0, 2))
    assert moves == {(0, 0): (0, 2), (0, 2): (0, 0)}
    assert new.rect((0, 2)) == (0, 2, 2, 1)
    # The cells left behind are empty, not new panels
    assert new.is_empty((0, 0)) and new.is_empty((1, 0))


def test_move_shrinks_span_when_it_does_not_fit():
    lay = PanelLayout(2, 2, spans={(0, 0): (2, 1)}, empty=[(0, 1)])
    new, _ = lay.move((0, 0), (0, 1))
    assert new.rect((0, 1)) == (0, 1, 1, 1)


def test_move_onto_itself_is_refused():
    lay = PanelLayout(2, 2, spans={(0, 0): (2, 2)})
    assert lay.move((0, 0), (1, 1)) is None


def test_resize_only_into_empty_cells():
    lay = PanelLayout(2, 2, empty=[(0, 1)])
    assert lay.resize((0, 0), 2, 1) is None  # (1,0) is a panel
    new, _ = lay.resize((0, 0), 1, 2)
    assert new.rect((0, 0)) == (0, 0, 1, 2)
    # Shrinking leaves the cell empty again
    back, _ = new.resize((0, 0), 1, 1)
    assert back.is_empty((0, 1))


def test_remove_add_fill_reset():
    lay = PanelLayout(2, 2, spans={(0, 0): (1, 2)})
    new, _ = lay.remove((0, 0))
    assert new.is_empty((0, 0)) and new.is_empty((0, 1))
    new, _ = new.add((0, 1))
    assert new.anchors() == [(0, 1), (1, 0), (1, 1)]
    new, _ = new.fill_empty()
    assert len(new.anchors()) == 4
    assert lay.reset()[0].anchors() == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_round_trip_through_params():
    lay = PanelLayout(3, 2, spans={(0, 0): (2, 1)}, empty=[(2, 1)])
    params = {'NumOfRows': 3, 'NumOfCols': 2}
    lay.to_params(params)
    again = PanelLayout.from_params(params)
    assert again.resolve() == lay.resolve()


def test_growing_grid_adds_panels_in_new_cells():
    params = {'NumOfRows': 1, 'NumOfCols': 2, 'EmptyCells': [[0, 1]]}
    params['NumOfRows'] = 2
    lay = PanelLayout.from_params(params)
    assert lay.anchors() == [(0, 0), (1, 0), (1, 1)]
