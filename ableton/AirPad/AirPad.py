"""
AirPad control surface script for Ableton Live 11 / 12 (Session View).

Receives AirPad's commands (channel 16 notes, see midi/session_protocol.py in
the AirPad project) and controls Session View:

* 8x8 clip slots inside the red "session box": launch a clip (Live applies
  its Global Launch Quantization, 1 Bar by default, so loops start on the next
  bar), or stop it if it is already playing;
* scene launch, per-track stop, stop all, transport play/stop;
* moving the session box.

It reports the state and colour of every slot in the box back to AirPad
(clip colours, playing / queued / recording) so the pads mirror Session View.
State is polled in update_display() (Live calls it about every 100 ms), which
avoids listener bookkeeping and is cheap for 64 slots.

Written as a plain script against the Live API (no framework), compatible
with Live's Python 3.7+ interpreter. Errors go to Live's Log.txt.
"""

import Live

CH = 15  # MIDI channel 16
R_CH, G_CH, B_CH = 12, 13, 14
NOTE_ON, CC = 0x90, 0xB0
W, H = 8, 8

CLIP_BASE, SCENE_BASE, TRACK_STOP_BASE = 0, 64, 72
STOP_ALL, NAV_UP, NAV_DOWN, NAV_LEFT, NAV_RIGHT, REFRESH, PLAY_TOGGLE = 80, 81, 82, 83, 84, 85, 86
PAGE_UP, PAGE_DOWN, PAGE_LEFT, PAGE_RIGHT = 88, 89, 90, 91

NONE, STOPPED, PLAYING, TRIGGERED, RECORDING, SLOT_TRIGGERED, EMPTY = 0, 1, 2, 3, 4, 5, 6
FULL_RESEND_EVERY = 50  # update_display calls (~5 s)
# AirPad sends every command at velocity 127. Our own feedback notes carry a
# state (0-6) as velocity, so anything below this is an echo of our output
# (Control Surface Output set to the same loopMIDI port as Input) and must
# never be treated as a command, or Live would launch/stop clips on its own.
COMMAND_MIN_VELOCITY = 100


class AirPad(object):
    def __init__(self, c_instance):
        self._c = c_instance
        self._track_offset = 0
        self._scene_offset = 0
        self._cache = {}
        self._calls = 0
        self._echo_warned = False
        self._update_highlight()
        self.log("AirPad control surface loaded")
        self._c.show_message("AirPad connected")

    # -- Live boilerplate ----------------------------------------------------------
    def log(self, msg):
        self._c.log_message("AirPad: " + str(msg))

    def application(self):
        return Live.Application.get_application()

    def song(self):
        return self._c.song()

    def disconnect(self):
        self._cache = {}

    def connect_script_instances(self, instanciated_scripts):
        pass

    def instance_identifier(self):
        return self._c.instance_identifier()

    def can_lock_to_devices(self):
        return False

    def suggest_input_port(self):
        return "AirPad"

    def suggest_output_port(self):
        return "AirPad Return"

    def suggest_map_mode(self, cc_no, channel):
        return Live.MidiMap.MapMode.absolute

    def port_settings_changed(self):
        self._cache = {}

    def refresh_state(self):
        self._cache = {}
        self._update_highlight()

    def request_rebuild_midi_map(self):
        self._c.request_rebuild_midi_map()

    def build_midi_map(self, midi_map_handle):
        script_handle = self._c.handle()
        for note in range(0, 96):
            Live.MidiMap.forward_midi_note(script_handle, midi_map_handle, CH, note)

    def update_display(self):
        self._calls += 1
        if self._calls % FULL_RESEND_EVERY == 0:
            self._cache = {}
        try:
            self._sync()
        except Exception as exc:  # never let an error stop Live's update loop
            self.log("sync error: %r" % (exc,))

    # -- input ---------------------------------------------------------------------
    def receive_midi(self, midi_bytes):
        if len(midi_bytes) != 3:
            return
        status, note, velocity = midi_bytes
        if status != (NOTE_ON | CH) or velocity == 0:
            return
        if velocity < COMMAND_MIN_VELOCITY:
            if not self._echo_warned:
                self._echo_warned = True
                self.log("ignoring echoed feedback; set the Control Surface Output to 'AirPad Return', not 'AirPad'")
                self._c.show_message("AirPad: set Control Surface Output to 'AirPad Return' (MIDI is looping back)")
            return
        try:
            self._handle(note)
        except Exception as exc:
            self.log("command %d failed: %r" % (note, exc))

    def _handle(self, note):
        song = self.song()
        tracks = list(song.visible_tracks)
        scenes = list(song.scenes)
        if CLIP_BASE <= note < CLIP_BASE + W * H:
            r, c = divmod(note - CLIP_BASE, W)
            ti, si = self._track_offset + c, self._scene_offset + r
            if ti < len(tracks) and si < len(tracks[ti].clip_slots):
                slot = tracks[ti].clip_slots[si]
                if slot.has_clip and slot.clip.is_playing and not slot.clip.is_triggered:
                    slot.clip.stop()  # quantized like a launch
                else:
                    slot.fire()
        elif SCENE_BASE <= note < SCENE_BASE + H:
            si = self._scene_offset + note - SCENE_BASE
            if si < len(scenes):
                scenes[si].fire()
        elif TRACK_STOP_BASE <= note < TRACK_STOP_BASE + W:
            ti = self._track_offset + note - TRACK_STOP_BASE
            if ti < len(tracks):
                tracks[ti].stop_all_clips()
        elif note == STOP_ALL:
            song.stop_all_clips()
        elif note == PLAY_TOGGLE:
            if song.is_playing:
                song.stop_playing()
            else:
                song.start_playing()
        elif note == REFRESH:
            self._cache = {}
        elif note in (NAV_UP, NAV_DOWN, NAV_LEFT, NAV_RIGHT, PAGE_UP, PAGE_DOWN, PAGE_LEFT, PAGE_RIGHT):
            step = 1 if note < PAGE_UP else 8
            kind = note if note < PAGE_UP else note - (PAGE_UP - NAV_UP)
            if kind == NAV_UP:
                self._scene_offset -= step
            elif kind == NAV_DOWN:
                self._scene_offset += step
            elif kind == NAV_LEFT:
                self._track_offset -= step
            elif kind == NAV_RIGHT:
                self._track_offset += step
            self._scene_offset = max(0, min(self._scene_offset, max(0, len(scenes) - 1)))
            self._track_offset = max(0, min(self._track_offset, max(0, len(tracks) - 1)))
            self._update_highlight()
            self._c.show_message("AirPad: tracks %d-%d, scenes %d-%d" % (
                self._track_offset + 1, self._track_offset + W, self._scene_offset + 1, self._scene_offset + H))

    def _update_highlight(self):
        try:
            self._c.set_session_highlight(self._track_offset, self._scene_offset, W, H, False)
        except Exception as exc:
            self.log("highlight failed: %r" % (exc,))

    # -- feedback --------------------------------------------------------------------
    def _send(self, key, msg):
        if self._cache.get(key) != msg:
            self._cache[key] = msg
            self._c.send_midi(msg)

    def _send_pad(self, pad, state, color):
        self._send(("n", pad), (NOTE_ON | CH, pad, state))
        r, g, b = (color >> 16) & 255, (color >> 8) & 255, color & 255
        self._send(("r", pad), (CC | R_CH, pad, r >> 1))
        self._send(("g", pad), (CC | G_CH, pad, g >> 1))
        self._send(("b", pad), (CC | B_CH, pad, b >> 1))

    def _sync(self):
        song = self.song()
        tracks = list(song.visible_tracks)
        scenes = list(song.scenes)
        for r in range(H):
            si = self._scene_offset + r
            for c in range(W):
                ti = self._track_offset + c
                state, color = NONE, 0
                if ti < len(tracks) and si < len(scenes):
                    track = tracks[ti]
                    slots = track.clip_slots
                    if si < len(slots):
                        slot = slots[si]
                        if slot.has_clip:
                            clip = slot.clip
                            color = clip.color
                            if clip.is_recording:
                                state = RECORDING
                            elif clip.is_triggered:
                                state = TRIGGERED
                            elif clip.is_playing:
                                state = PLAYING
                            else:
                                state = STOPPED
                        else:
                            state = SLOT_TRIGGERED if slot.is_triggered else EMPTY
                            color = track.color
                self._send_pad(CLIP_BASE + r * W + c, state, color)
            # scene buttons
            if si < len(scenes):
                scene = scenes[si]
                self._send_pad(SCENE_BASE + r, TRIGGERED if scene.is_triggered else STOPPED, scene.color or 0x808080)
            else:
                self._send_pad(SCENE_BASE + r, NONE, 0)
        for c in range(W):
            ti = self._track_offset + c
            if ti < len(tracks):
                track = tracks[ti]
                if track.fired_slot_index == -2:
                    st = 3  # stop queued
                elif track.playing_slot_index >= 0:
                    st = 2
                else:
                    st = 1
                self._send_pad(TRACK_STOP_BASE + c, st, track.color)
            else:
                self._send_pad(TRACK_STOP_BASE + c, 0, 0)
        self._send(("cc", 0), (CC | CH, 0, min(127, self._track_offset)))
        self._send(("cc", 1), (CC | CH, 1, min(127, self._scene_offset)))
        self._send(("cc", 2), (CC | CH, 2, 1 if song.is_playing else 0))
