import time

import mido
import pytest

from config import ClockConfig
from midi.clock import PPQN, Transport, quantize_ticks


def test_quantize_ticks():
    assert quantize_ticks("off", 4) == 0
    assert quantize_ticks("1/16", 4) == 6
    assert quantize_ticks("bar", 4) == 96
    assert quantize_ticks("bar", 3) == 72
    with pytest.raises(ValueError):
        quantize_ticks("1/3", 4)


def test_internal_clock_ticks_at_tempo():
    tr = Transport(ClockConfig(bpm=300.0))
    ticks = []
    tr.subscribe(lambda t, s: ticks.append((t, time.perf_counter())))
    tr.start()
    time.sleep(0.6)
    tr.stop()
    # 300 BPM = 120 ticks/s
    assert 55 <= len(ticks) <= 80
    assert tr.source == "internal"


def test_external_clock_start_songpos_and_tempo():
    tr = Transport(ClockConfig())
    got = []
    tr.subscribe(lambda t, s: got.append((t, s)))
    now = 100.0
    tr.handle_midi(mido.Message("start"), now)
    for i in range(PPQN * 4 + 1):  # one bar at 120 BPM
        now += 60 / (120 * PPQN)
        tr.handle_midi(mido.Message("clock"), now)
    assert got[0] == (0, "external")  # first clock after Start is the downbeat
    assert got[-1][0] == PPQN * 4  # start of bar 2


def test_external_songpos():
    tr = Transport(ClockConfig())
    tr.handle_midi(mido.Message("songpos", pos=16), 1.0)  # 16 sixteenths = bar 2
    got = []
    tr.subscribe(lambda t, s: got.append(t))
    tr.handle_midi(mido.Message("clock"), 1.01)
    assert got == [96]


def test_internal_source_ignores_midi():
    tr = Transport(ClockConfig(source="internal"))
    got = []
    tr.subscribe(lambda t, s: got.append(t))
    tr.handle_midi(mido.Message("clock"), 1.0)
    assert got == []


def test_invalid_config():
    with pytest.raises(ValueError):
        Transport(ClockConfig(source="link"))
