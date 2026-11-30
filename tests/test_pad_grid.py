import pytest

from config import ControllerConfig
from controller.pad_grid import PadGrid, note_name


def grid(**kw):
    return PadGrid(ControllerConfig(**kw))


def test_drum_rack_layout_bottom_left_is_base_note():
    g = grid()
    assert g.pads[12].note == 36  # bottom-left (row 3, col 0)
    assert g.pads[15].note == 39
    assert g.pads[0].note == 48  # top-left
    assert g.pads[3].note == 51


def test_custom_notes_and_validation():
    g = grid(notes=tuple(range(60, 76)))
    assert g.pads[0].note == 60
    with pytest.raises(ValueError):
        grid(notes=(1, 2, 3))
    with pytest.raises(ValueError):
        grid(base_note=120)


def test_note_name():
    assert note_name(36) == "C1" and note_name(60) == "C3" and note_name(61) == "C#3"


@pytest.mark.parametrize("cursor,idx", [((0.1, 0.1), 0), ((0.9, 0.1), 3), ((0.1, 0.9), 12), ((1.0, 1.0), 15), ((0.6, 0.4), 6)])
def test_pad_at(cursor, idx):
    assert grid().pad_at(cursor) == idx


def test_pad_at_outside():
    assert grid().pad_at((1.2, 0.5)) is None


def test_hover_is_sticky_near_border():
    g = grid()
    assert g.set_hover(1, (0.24, 0.1), margin=0.12) == 0
    assert g.set_hover(1, (0.26, 0.1), margin=0.12) == 0  # just across the border: stays
    assert g.set_hover(1, (0.30, 0.1), margin=0.12) == 1  # clearly inside the next pad


def test_press_release_events_and_counts():
    g = grid()
    on = g.press(5, owner=1, t=1.0)
    assert on.kind == "on" and on.note == g.pads[5].note and on.velocity == 100
    assert g.views(1.1)[5].held and g.views(1.1)[5].hits == 1
    off = g.release(1, 1.2)
    assert [e.kind for e in off] == ["off"] and not g.views(1.3)[5].held


def test_owner_holds_one_pad_only():
    g = grid()
    g.press(0, 1, 0.0)
    g.press(1, 1, 0.1)
    v = g.views(0.2)
    assert not v[0].held and v[1].held


def test_two_owners_note_off_only_after_last_release():
    g = grid()
    g.press(3, 1, 0.0)
    g.press(3, 2, 0.1)  # retrigger by the other hand
    assert g.release(1, 0.2) == []
    assert [e.kind for e in g.release(2, 0.3)] == ["off"]


def test_release_all():
    g = grid()
    g.press(0, 1, 0)
    g.press(9, "mouse", 0)
    assert sorted(e.pad for e in g.release_all(1)) == [0, 9]
    assert not any(v.held for v in g.views(2))
