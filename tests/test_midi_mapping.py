import pytest

from config import DrumConfig, NoteConfig, StripsConfig
from midi.midi_mapping import drum_notes, note_layout, note_name, strip_specs


def test_note_name():
    assert note_name(36) == "C1" and note_name(60) == "C3" and note_name(61) == "C#3"


def test_drum_quadrants_8x8():
    n = drum_notes(DrumConfig(), 8, 8)
    # bottom-left block (rows 4-7, cols 0-3) = 36-51, Drum Rack order
    assert n[7 * 8 + 0] == 36 and n[7 * 8 + 3] == 39 and n[4 * 8 + 0] == 48 and n[4 * 8 + 3] == 51
    assert n[7 * 8 + 4] == 52  # bottom-right block starts at 52
    assert n[3 * 8 + 0] == 68  # top-left block
    assert n[0 * 8 + 7] == 99  # top-right corner
    assert len(set(n)) == 64


def test_drum_linear_and_custom():
    assert drum_notes(DrumConfig(layout="linear"), 4, 4)[12] == 36
    assert drum_notes(DrumConfig(layout="custom", notes=tuple(range(16))), 4, 4)[5] == 5
    with pytest.raises(ValueError):
        drum_notes(DrumConfig(layout="custom", notes=(1, 2)), 4, 4)
    with pytest.raises(ValueError):
        drum_notes(DrumConfig(base_note=100), 8, 8)


def test_note_in_key_c_major():
    pads = note_layout(NoteConfig(root=0, scale="major", octave=2, layout="in_key"), 8, 8)
    bottom = [pads[7 * 8 + c].note for c in range(8)]
    assert bottom == [48, 50, 52, 53, 55, 57, 59, 60]  # C2 major scale
    assert pads[6 * 8].note == 53  # next row up starts a 4th higher (F)
    assert pads[7 * 8].is_root and all(p.in_scale for p in pads)


def test_note_chromatic_marks_scale():
    pads = note_layout(NoteConfig(root=9, scale="minor", octave=2, layout="chromatic"), 8, 8)
    first = pads[7 * 8]
    assert first.note == 57 and first.is_root  # A2
    assert pads[7 * 8 + 1].in_scale is False  # A#
    assert pads[6 * 8].note == 62  # row up = +5 semitones


def test_note_invalid():
    with pytest.raises(ValueError):
        note_layout(NoteConfig(scale="nope"), 8, 8)


def test_strip_specs():
    specs = strip_specs(StripsConfig())
    assert [s.cc for s in specs] == [7, 10, 91, 92, 74, 1, 11, 16] and specs[1].initial == 64
    with pytest.raises(ValueError):
        strip_specs(StripsConfig(ccs=(7, 10, 91, 92, 74, 1, 11, 200)))
