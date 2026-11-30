from config import MidiConfig
from midi.midi_devices import find_output
from midi.midi_engine import MidiEngine


class FakePort:
    def __init__(self, name, fail_after=None):
        self.name, self.messages, self.closed, self.fail_after = name, [], False, fail_after

    def send(self, msg):
        if self.fail_after is not None and len(self.messages) >= self.fail_after:
            raise OSError("device gone")
        self.messages.append(msg)

    def close(self):
        self.closed = True


def make(ports=("loopMIDI Port", "AirPad"), **cfg):
    opened = []

    def opener(name, virtual):
        p = FakePort(name)
        opened.append(p)
        return p

    eng = MidiEngine(MidiConfig(reconnect_interval_s=0.05, **cfg), opener=opener, lister=lambda: list(ports))
    return eng.start(), opened


def summary(port):
    return [(m.type, getattr(m, "note", getattr(m, "control", None)), getattr(m, "velocity", getattr(m, "value", None))) for m in port.messages]


def test_find_output_priority_and_case():
    avail = ["Microsoft GS Wavetable Synth", "loopMIDI Port", "airpad 1"]
    assert find_output(("AirPad", "loopMIDI"), avail) == "airpad 1"
    assert find_output(("nothing",), avail) is None


def test_connects_to_preferred_name():
    eng, opened = make()
    assert eng.connected and opened[0].name == "AirPad"
    eng.stop()


def test_notes_and_channel():
    eng, opened = make()
    eng.note_on(9, 36, 100)
    eng.note_off(9, 36)
    assert summary(opened[0]) == [("note_on", 36, 100), ("note_off", 36, 0)]
    assert opened[0].messages[0].channel == 9
    assert not eng.active_notes
    eng.stop()


def test_output_never_uses_clock_port():
    opened = []
    eng = MidiEngine(MidiConfig(), input_names=("AirPad Return",),
                     opener=lambda n, v: opened.append(FakePort(n)) or opened[-1],
                     lister=lambda: ["AirPad Return", "AirPad"],
                     in_opener=lambda n: FakeIn(n, []), in_lister=lambda: ["AirPad Return"]).start()
    assert eng.port_name == "AirPad" and eng.input_name == "AirPad Return"
    eng.stop()


class FakeIn:
    def __init__(self, name, msgs):
        self.name, self.msgs, self.closed = name, list(msgs), False

    def iter_pending(self):
        out, self.msgs = self.msgs, []
        return iter(out)

    def close(self):
        self.closed = True


def test_input_messages_reach_callback():
    import time

    import mido
    got = []
    msgs = [mido.Message("start"), mido.Message("clock"), mido.Message("note_on", channel=15, note=3, velocity=2)]
    eng = MidiEngine(MidiConfig(), input_names=("Ret",), on_input=lambda m, t: got.append(m.type),
                     opener=lambda n, v: FakePort(n), lister=lambda: ["AirPad"],
                     in_opener=lambda n: FakeIn(n, msgs), in_lister=lambda: ["Ret"]).start()
    deadline = time.time() + 2
    while len(got) < 3 and time.time() < deadline:
        time.sleep(0.01)
    eng.stop()
    assert got == ["start", "clock", "note_on"]


def test_retrigger_closes_previous_note_first():
    eng, opened = make()
    eng.note_on(0, 40, 90)
    eng.note_on(0, 40, 100)
    assert summary(opened[0]) == [("note_on", 40, 90), ("note_off", 40, 0), ("note_on", 40, 100)]
    eng.stop()


def test_velocity_zero_mode():
    eng, opened = make(note_off_mode="velocity_zero")
    eng.note_on(0, 50, 64)
    eng.note_off(0, 50)
    assert summary(opened[0])[-1] == ("note_on", 50, 0)
    eng.stop()


def test_stop_releases_held_notes_and_sends_all_notes_off():
    eng, opened = make()
    eng.note_on(0, 36, 100)
    eng.note_on(3, 60, 100)
    eng.stop()
    msgs = summary(opened[0])
    assert ("note_off", 36, 0) in msgs and ("note_off", 60, 0) in msgs
    ccs = [(m.channel, m.control) for m in opened[0].messages if m.type == "control_change"]
    assert (0, 123) in ccs and (3, 123) in ccs
    assert opened[0].closed and not eng.active_notes
    eng.stop()  # idempotent


def test_no_port_then_port_appears():
    ports = []
    opened = []
    eng = MidiEngine(MidiConfig(reconnect_interval_s=0.02, use_virtual_port=False),
                     opener=lambda n, v: opened.append(FakePort(n)) or opened[-1], lister=lambda: list(ports)).start()
    assert eng.status == "no port"
    eng.note_on(0, 36, 100)  # dropped, not registered
    assert not eng.active_notes
    ports.append("loopMIDI Port")
    import time
    deadline = time.time() + 2
    while not eng.connected and time.time() < deadline:
        time.sleep(0.01)
    assert eng.connected and eng.port_name == "loopMIDI Port"
    eng.stop()


def test_virtual_port_when_nothing_matches():
    eng, opened = make(ports=())
    assert eng.port_name == "AirPad (virtual)"
    eng.stop()


def test_send_failure_marks_error_and_reconnects():
    ports = ["AirPad"]
    opened = []

    def opener(n, v):
        opened.append(FakePort(n, fail_after=1 if not opened else None))
        return opened[-1]

    eng = MidiEngine(MidiConfig(reconnect_interval_s=0.02), opener=opener, lister=lambda: ports).start()
    eng.note_on(0, 36, 100)
    eng.note_on(0, 38, 100)  # fails -> port closed
    assert opened[0].closed and not eng.active_notes
    import time
    deadline = time.time() + 2
    while len(opened) < 2 and time.time() < deadline:
        time.sleep(0.01)
    assert eng.connected and len(opened) == 2
    eng.stop()


def test_next_port_cycles():
    eng, opened = make(ports=("AirPad", "loopMIDI Port", "Other"))
    assert eng.port_name == "AirPad"
    assert eng.next_port() == "loopMIDI Port"
    assert eng.next_port() == "Other"
    eng.stop()
