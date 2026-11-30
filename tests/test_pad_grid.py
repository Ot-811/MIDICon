import pytest

from controller.pad_grid import PadGrid


def grid(rows=4, cols=4):
    g = PadGrid(rows, cols)
    g.set_layout(list(range(36, 36 + rows * cols)), [(200, 0, 0)] * (rows * cols))
    return g


@pytest.mark.parametrize("cursor,idx", [((0.1, 0.1), 0), ((0.9, 0.1), 3), ((0.1, 0.9), 12), ((1.0, 1.0), 15), ((0.6, 0.4), 6)])
def test_pad_at(cursor, idx):
    assert grid().pad_at(cursor) == idx


def test_pad_at_outside():
    assert grid().pad_at((1.2, 0.5)) is None


def test_layout_size_checked():
    with pytest.raises(ValueError):
        PadGrid(2, 2).set_layout([1, 2, 3], [(0, 0, 0)] * 3)


def test_hover_is_sticky_near_border():
    g = grid()
    assert g.set_hover(1, (0.24, 0.1), margin=0.12) == 0
    assert g.set_hover(1, (0.26, 0.1), margin=0.12) == 0
    assert g.set_hover(1, (0.30, 0.1), margin=0.12) == 1


def test_press_release_events_and_counts():
    g = grid()
    on = g.press(5, owner=1, t=1.0)
    assert on.kind == "on" and on.note == 41 and on.velocity == 100
    assert g.views(1.1)[5].held and g.views(1.1)[5].hits == 1
    off = g.release(1, 1.2)
    assert [e.kind for e in off] == ["off"] and not g.views(1.3)[5].held


def test_silent_pad_does_not_press():
    g = PadGrid(1, 2)
    g.set_layout([-1, 40], [(0, 0, 0)] * 2)
    assert g.press(0, 1, 0) is None


def test_owner_holds_one_pad_only():
    g = grid()
    g.press(0, 1, 0.0)
    g.press(1, 1, 0.1)
    v = g.views(0.2)
    assert not v[0].held and v[1].held


def test_two_owners_note_off_only_after_last_release():
    g = grid()
    g.press(3, 1, 0.0)
    g.press(3, 2, 0.1)
    assert g.release(1, 0.2) == []
    assert [e.kind for e in g.release(2, 0.3)] == ["off"]


def test_release_all_includes_latched():
    g = grid()
    g.press(0, 1, 0)
    g.set_playing(9, True, 0)
    assert sorted(e.pad for e in g.release_all(1)) == [0, 9]
    assert not any(v.held or v.playing for v in g.views(2))


def test_queue_and_play_state():
    g = grid()
    g.set_queued(2, "start")
    assert g.views(0)[2].queued == "start"
    g.set_playing(2, True, 0.5)
    v = g.views(0.6)[2]
    assert v.playing and v.queued == "" and v.hits == 1
