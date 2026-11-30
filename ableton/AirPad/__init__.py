# AirPad control surface for Ableton Live 11/12.
# Copy this "AirPad" folder to:  Documents\Ableton\User Library\Remote Scripts\AirPad
# then choose "AirPad" as a Control Surface in Settings > Link, Tempo & MIDI.
from .AirPad import AirPad


def create_instance(c_instance):
    return AirPad(c_instance)
