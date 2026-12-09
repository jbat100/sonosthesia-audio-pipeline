"""Playback of the mix: the audio callback, seek and scrub.

`Engine.render` is the whole of the callback. It copies from an array it
was handed and moves a cursor; it takes no lock and calls nothing of Qt.
The window talks to it through a few attributes that are each written in
one assignment. Tests call `render` themselves, so none of this needs an
audio device.

Positions given to and returned by the engine are samples of the file
(ticks). When the device cannot play the rate of the file, the audio is
resampled once and the engine keeps the ratio between the two.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .clock import Clock

FADE_SECONDS = 0.005        # on each side of a seek, and on play and pause
GRAIN_SECONDS = 0.05        # length of a scrub grain
DEFAULT_LATENCY = 0.05      # seconds asked of the device


class Engine:
    def __init__(self):
        self._mix: Optional[np.ndarray] = None      # [samples, 2] float32, at the played rate
        self._n = 0
        self.sample_rate = 0        # of the file
        self.play_rate = 0          # of the stream
        self._ratio = 1.0           # played samples per sample of the file
        self._cursor = 0            # next sample to write
        self._want = False          # asked by the window
        self._on = False            # what the callback is doing
        self._floor = 0
        self._seek = (0, 0)         # (sequence, target), written by the window
        self._seek_done = 0
        self._scrub = (0, 0)
        self._scrub_done = 0
        self._grain_at = -1
        self._grain_pos = 0
        self._gain = 1.0
        self._fade = 1
        self._ramps = {}
        self._window = np.zeros((1, 1), dtype=np.float32)
        self._latency = 0.0
        self.stream = None
        self.clock: Optional[Clock] = None
        self.error = ""             # why there is no sound, for the window to show
        self.note = ""              # something worth saying that is not an error
        self.status = ""            # last under-run reported by the device
        self.offset_ms = 0.0

    # ------------------------------------------------------------ the audio
    def load(self, samples: Optional[np.ndarray], sample_rate: int) -> None:
        """Take the audio to play, without opening a device. `samples` is
        [samples, 2] float32."""
        self.close()
        self._mix = samples
        self._n = 0 if samples is None else int(samples.shape[0])
        self.sample_rate = self.play_rate = int(sample_rate)
        self._ratio = 1.0
        self._cursor = 0
        self._want = self._on = False
        self._seek_done = self._seek[0]
        self._scrub_done = self._scrub[0]
        self._grain_at = -1
        self._prepare()

    def _prepare(self) -> None:
        rate = max(1, self.play_rate)
        self._fade = max(1, int(FADE_SECONDS * rate))
        self._ramps = {}
        grain = max(2, int(GRAIN_SECONDS * rate))
        self._window = np.hanning(grain).astype(np.float32)[:, None]

    def _ramp(self, length: int):
        """(rising, falling) ramps of `length` samples. Built once per length."""
        ramps = self._ramps.get(length)
        if ramps is None:
            up = (np.arange(length, dtype=np.float32) / max(1, length))[:, None]
            ramps = self._ramps[length] = (up, np.ascontiguousarray(1.0 - up))
        return ramps

    # ----------------------------------------------------------- the device
    def open(self, device=None, latency: float = DEFAULT_LATENCY) -> bool:
        """Open and start the output stream for the audio loaded. The stream
        then runs until `close`, writing silence while paused. Returns
        whether there is sound; `error` says why not."""
        self.error = self.note = ""
        if self._mix is None:
            return False
        try:
            import sounddevice as sd
        except (ImportError, OSError) as exc:
            self.error = f"no audio output: {exc}"
            return False
        attempts = [(self.sample_rate, None)]
        try:
            info = sd.query_devices(device, "output")
            if "WASAPI" in sd.query_hostapis(info["hostapi"])["name"]:
                # shared mode plays one rate; let Windows convert the others
                attempts.append((self.sample_rate, sd.WasapiSettings(auto_convert=True)))
            fallback = int(round(info["default_samplerate"]))
            if fallback != self.sample_rate:
                attempts.append((fallback, None))
        except Exception as exc:        # no device, or one that cannot be asked
            self.error = f"no audio output: {exc}"
            return False
        last = None
        for rate, extra in attempts:
            try:
                if rate != self.play_rate:
                    self._resample(rate)
                self.stream = sd.OutputStream(
                    samplerate=rate, channels=2, dtype="float32", device=device,
                    latency=latency, callback=self._callback, extra_settings=extra)
                self._latency = float(self.stream.latency)
                self.clock = Clock(self.play_rate, self._stream_time, self.offset_ms)
                self.stream.start()
                if rate != self.sample_rate:
                    self.note = (f"the device does not play {self.sample_rate} Hz; "
                                 f"the audio was resampled to {rate} Hz")
                return True
            except Exception as exc:    # PortAudioError, or a failed resample
                last = exc
                self.stream = None
        self.error = f"no audio output: {last}"
        return False

    def _resample(self, rate: int) -> None:
        position = self.position()
        source = self._mix
        try:
            import soxr
            played = soxr.resample(source, self.play_rate, rate).astype(np.float32)
        except ImportError:
            from math import gcd

            from scipy.signal import resample_poly
            g = gcd(int(rate), int(self.play_rate))
            played = resample_poly(source, rate // g, self.play_rate // g, axis=0).astype(np.float32)
        self._mix = np.ascontiguousarray(played)
        self._n = int(self._mix.shape[0])
        self.play_rate = int(rate)
        self._ratio = self.play_rate / self.sample_rate
        self._prepare()
        self._cursor = self._internal(position)

    def close(self) -> None:
        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        self.clock = None
        self._on = self._want = False

    def _stream_time(self) -> float:
        stream = self.stream
        return float(stream.time) if stream is not None else 0.0

    def _callback(self, outdata, frames, time, status) -> None:
        if status:
            self.status = str(status)
        dac = time.outputBufferDacTime
        if dac <= 0.0:
            dac = time.currentTime + self._latency
        self.render(outdata, frames, dac)

    # --------------------------------------------------------- the callback
    def render(self, out: np.ndarray, frames: int, dac_time: float) -> None:
        """Write the next `frames` samples to `out` ([frames, 2] float32)."""
        out.fill(0.0)
        mix = self._mix
        if mix is None:
            return
        n = self._n
        cursor = self._cursor
        sequence, target = self._seek
        jump = sequence != self._seek_done
        want = self._want
        clock = self.clock
        fade = min(self._fade, frames // 2)

        if self._on:
            if not want:                                    # pause: fade out
                k = min(fade, n - cursor)
                if k > 0:
                    np.multiply(mix[cursor:cursor + k], self._ramp(k)[1], out=out[:k])
                    cursor += k
                if jump:
                    cursor = target
                    self._seek_done = sequence
                self._on = False
                self._cursor = cursor
            else:
                written = 0
                if jump:                                    # seek: out of the old place, into the new
                    k = min(fade, n - cursor)
                    if k > 0:
                        np.multiply(mix[cursor:cursor + k], self._ramp(k)[1], out=out[:k])
                    written = fade
                    cursor = target
                    self._seek_done = sequence
                    self._floor = target
                m = min(frames - written, n - cursor)
                if m > 0:
                    out[written:written + m] = mix[cursor:cursor + m]
                    if jump:
                        g = min(fade, m)
                        if g > 0:
                            out[written:written + g] *= self._ramp(g)[0]
                if clock is not None:
                    clock.mark(cursor - written, dac_time, self._floor)
                cursor += max(m, 0)
                self._cursor = cursor
                if cursor >= n:                             # end of the track
                    self._on = False
                    self._want = False
        else:
            if jump:
                cursor = target
                self._seek_done = sequence
                self._cursor = cursor
            if want:
                if cursor >= n:
                    self._want = False
                else:                                       # play: fade in
                    m = min(frames, n - cursor)
                    out[:m] = mix[cursor:cursor + m]
                    g = min(fade, m)
                    if g > 0:
                        out[:g] *= self._ramp(g)[0]
                    self._floor = cursor
                    if clock is not None:
                        clock.mark(cursor, dac_time, cursor)
                    self._cursor = cursor + m
                    self._on = True
                    self._grain_at = -1
            else:
                self._render_grain(out, frames, mix, n)

        gain = self._gain
        if gain != 1.0:
            out *= gain

    def _render_grain(self, out, frames, mix, n) -> None:
        """Scrubbing: a short windowed grain from where the drag is. A new
        grain starts only when the drag has moved since the last one, so
        nothing sounds while it rests."""
        if self._grain_at < 0:
            sequence, at = self._scrub
            if sequence == self._scrub_done:
                return
            self._scrub_done = sequence
            self._grain_at, self._grain_pos = at, 0
        window = self._window
        start = self._grain_at + self._grain_pos
        k = min(frames, len(window) - self._grain_pos, n - start)
        if k > 0:
            np.multiply(mix[start:start + k], window[self._grain_pos:self._grain_pos + k], out=out[:k])
            self._grain_pos += k
        if k <= 0 or self._grain_pos >= len(window):
            self._grain_at = -1

    # ------------------------------------------------------- for the window
    def _internal(self, sample: float) -> int:
        return int(min(max(round(sample * self._ratio), 0), self._n))

    @property
    def samples(self) -> int:
        """Length of the audio, in samples of the file."""
        return int(round(self._n / self._ratio)) if self._n else 0

    @property
    def has_audio(self) -> bool:
        return self._mix is not None and self._n > 0

    @property
    def playing(self) -> bool:
        return self._want

    def play(self) -> None:
        if not self.has_audio:
            return
        if self._cursor >= self._n and self._seek[0] == self._seek_done:
            self.seek(0)
        self._want = True

    def pause(self) -> None:
        self._want = False

    def toggle(self) -> None:
        self.pause() if self._want else self.play()

    def stop(self) -> None:
        self.pause()
        self.seek(0)

    def seek(self, sample: float) -> None:
        target = self._internal(sample)
        if not self._on:
            self._cursor = target           # paused: the playhead is the cursor exactly
        self._seek = (self._seek[0] + 1, target)

    def scrub(self, sample: float) -> None:
        """A step of a drag of the playhead: a continuous seek while
        playing, a grain of sound while paused."""
        self.seek(sample)
        if not self._want:
            self._scrub = (self._scrub[0] + 1, self._internal(sample))

    def set_gain(self, gain: float) -> None:
        self._gain = float(min(max(gain, 0.0), 2.0))

    def set_offset(self, offset_ms: float) -> None:
        self.offset_ms = float(offset_ms)
        if self.clock is not None:
            self.clock.offset_ms = self.offset_ms

    def position(self) -> float:
        """The sample of the file being heard, or the cursor while paused."""
        sequence, target = self._seek
        if sequence != self._seek_done:
            played = target                 # a seek the callback has not taken yet
        elif self._on and self.clock is not None:
            played = min(self.clock.audible(self._cursor), self._n)
        else:
            played = self._cursor
        return played / self._ratio
