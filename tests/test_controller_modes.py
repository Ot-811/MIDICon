import mido
import pytest

from config import AppConfig
from controller.controller_modes import Controller
from midi import session_protocol as sp
from midi.clock import Transport
from tests.test_engine_flow import RecordingMidi


def make(mode="drum", **drum):
    cfg = AppConfig()
    cfg.controller.start_mode = mode
    for k, v in drum.items():
        setattr(cfg.drum, k, v)
    out = RecordingMidi()
    return Controller(cfg, out, Transport(cfg.clock)), out


def pad_cursor(idx, rows=8, cols=8):
    r, c = divmod(idx, cols)
    return ((c + 0.5) / cols, (r + 0.5) / rows)


BOTTOM_LEFT = 7 * 8  # note 36 in the drum layout


def test_drum_latch_bar_launch_waits_for_bar_line():
    ctl, out = make()
    ctl.press(1, pad_cursor(BOTTOM_LEFT))
    ctl.release(1)
    assert out.events == []  # queued, not sounding
    assert ctl.view().pads[BOTTOM_LEFT].queued == "start"
    for tick in range(1, 96):
        ctl.on_tick(tick, "internal")
    assert out.events == []  # still before the bar line
    ctl.on_tick(96, "internal")
    assert out.events == [("on", 0, 36)]
    assert ctl.view().pads[BOTTOM_LEFT].playing
    # second pinch: stop at the next bar
    ctl.press(1, pad_cursor(BOTTOM_LEFT))
    ctl.release(1)
    ctl.on_tick(150, "internal")
    assert out.events == [("on", 0, 36)]
    ctl.on_tick(192, "internal")
    assert out.events == [("on", 0, 36), ("off", 0, 36)]


def test_drum_pinch_on_queued_pad_cancels():
    ctl, out = make()
    for _ in range(2):
        ctl.press(1, pad_cursor(BOTTOM_LEFT))
        ctl.release(1)
    ctl.on_tick(96, "internal")
    assert out.events == []


def test_latched_loop_survives_mode_switch_and_panic_stops_it():
    ctl, out = make()
    ctl.press(1, pad_cursor(BOTTOM_LEFT))
    ctl.release(1)
    ctl.set_mode("strips")
    ctl.on_tick(96, "internal")  # still launches while on another page
    assert out.events == [("on", 0, 36)]
    ctl.panic()
    assert ("panic",) in out.events
    assert not ctl.modes["drum"].grid.playing_pads()


def test_drum_quantized_momentary_released_before_bar_never_sounds():
    ctl, out = make(latch=False)
    ctl.press(1, pad_cursor(BOTTOM_LEFT))
    ctl.release(1)
    ctl.on_tick(96, "internal")
    assert out.events == []
    ctl.press(1, pad_cursor(BOTTOM_LEFT))
    ctl.on_tick(96, "internal")
    ctl.release(1)
    assert out.events == [("on", 0, 36), ("off", 0, 36)]


def test_drum_instant_mode():
    ctl, out = make(launch_quantize="off", latch=False)
    ctl.press(1, pad_cursor(BOTTOM_LEFT))
    ctl.release(1)
    assert out.events == [("on", 0, 36), ("off", 0, 36)]


def test_toggle_latch_stops_playing_pads():
    ctl, out = make(launch_quantize="off")
    ctl.press(1, pad_cursor(BOTTOM_LEFT))
    ctl.release(1)
    assert out.events == [("on", 0, 36)]
    ctl.modes["drum"].toggle_latch()
    assert out.events[-1] == ("off", 0, 36)


def test_note_mode_plays_on_note_channel():
    ctl, out = make("note")
    ctl.press(1, pad_cursor(BOTTOM_LEFT))
    ctl.release(1)
    assert out.events == [("on", 1, 48), ("off", 1, 48)]  # C2, channel 2


def test_note_mode_default_root_c():
    ctl, out = make("note")
    assert ctl.modes["note"].grid.pad(BOTTOM_LEFT).note == 48
    ctl.arrow(0, -1)  # up = octave up
    assert ctl.modes["note"].grid.pad(BOTTOM_LEFT).note == 60
    ctl.arrow(1, 0)  # right = key up a semitone
    assert ctl.modes["note"].grid.pad(BOTTOM_LEFT).note == 61


def test_mode_switch_releases_momentary_notes():
    ctl, out = make("note")
    ctl.press(1, pad_cursor(BOTTOM_LEFT))
    ctl.next_mode()
    assert out.events[-1][0] == "off" and ctl.mode.name == "strips"


def test_strips_send_cc_on_vertical_movement():
    ctl, out = make("strips")
    ctl.press(1, (0.06, 0.06))  # top of strip 0 (volume) -> 127
    ctl.drag(1, (0.06, 0.5))
    ctl.drag(1, (0.06, 0.5))  # no change -> no message
    ctl.release(1)
    ctl.drag(1, (0.06, 0.9))  # not grabbed any more
    ccs = [e for e in out.events if e[0] == "cc"]
    assert ccs[0] == ("cc", 0, 7, 127)
    assert ccs[1][2] == 7 and 60 <= ccs[1][3] <= 67
    assert len(ccs) == 2


def test_strip_stays_grabbed_when_hand_drifts_sideways():
    ctl, out = make("strips")
    ctl.press(1, (0.06, 0.5))
    ctl.drag(1, (0.2, 0.1))  # drifted into strip 1's column
    assert all(e[2] == 7 for e in out.events if e[0] == "cc")


def test_session_pinch_sends_clip_command_and_feedback_colours_pads():
    ctl, out = make("session")
    out.events.clear()
    ctl.press(1, pad_cursor(10, 9, 9))  # row 1, col 1 of the 9x9 session surface -> clip 9
    ctl.release(1)
    assert out.events == [("on", 15, 9), ("off", 15, 9)]
    # scene column and stop row
    ctl.press(1, pad_cursor(8, 9, 9))
    ctl.release(1)
    ctl.press(1, pad_cursor(80, 9, 9))
    ctl.release(1)
    assert ("on", 15, sp.SCENE_BASE) in out.events and ("on", 15, sp.STOP_ALL) in out.events
    # feedback: clip 9 playing in red
    s = ctl.session
    s.handle_midi(mido.Message("note_on", channel=15, note=9, velocity=sp.PLAYING), 1.0)
    s.handle_midi(mido.Message("control_change", channel=12, control=9, value=127), 1.0)
    v = ctl.view().pads[10]
    assert v.playing and v.color[0] > 200 and v.color[1] == 0


def test_session_arrows_send_navigation():
    ctl, out = make("session")
    out.events.clear()
    ctl.arrow(1, 0)
    ctl.arrow(0, 1, page=True)
    assert ("on", 15, sp.NAV_RIGHT) in out.events and ("on", 15, sp.PAGE_DOWN) in out.events


def test_bad_start_mode():
    cfg = AppConfig()
    cfg.controller.start_mode = "xyz"
    with pytest.raises(ValueError):
        Controller(cfg, RecordingMidi(), Transport(cfg.clock))
