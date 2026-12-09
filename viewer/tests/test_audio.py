"""Waveform levels, the spectrogram, the engine and the clock. None of
these needs an audio device: the test calls the callback itself."""
import unittest

import numpy as np

from sonosthesia_audio_pipeline.audio import HOP, frame_count
from sonosthesia_audio_viewer import pyramid, spectrogram
from sonosthesia_audio_viewer.clock import Clock
from sonosthesia_audio_viewer.engine import FADE_SECONDS, GRAIN_SECONDS, Engine

SR = 44100


class WaveformLevels(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.samples = rng.uniform(-1, 1, (100_003, 2)).astype(np.float32)
        self.pyramid = pyramid.build(self.samples, SR)

    def test_each_block_is_the_minimum_and_maximum_of_its_samples(self):
        self.assertEqual(self.pyramid.sizes[0], pyramid.BASE)
        self.assertGreater(len(self.pyramid.sizes), 2)
        for size, low, high in zip(self.pyramid.sizes, self.pyramid.lows, self.pyramid.highs):
            self.assertEqual(len(low), -(-len(self.samples) // size))
            for block in (0, 1, len(low) // 2, len(low) - 1):      # the last one is short
                part = self.samples[block * size:(block + 1) * size]
                self.assertEqual(low[block], part.min())
                self.assertEqual(high[block], part.max())

    def test_query_gives_about_a_block_per_pixel(self):
        times, low, high = self.pyramid.query(0, len(self.samples), 400)
        self.assertTrue(400 <= len(times) <= 400 * pyramid.FACTOR)
        self.assertTrue(np.all(low <= high))
        self.assertAlmostEqual(float(low.min()), float(self.samples.min()))
        self.assertAlmostEqual(float(high.max()), float(self.samples.max()))

    def test_close_zoom_returns_the_samples(self):
        times, low, high = self.pyramid.query(1000, 1100, 400)
        self.assertEqual(len(times), 100)
        np.testing.assert_array_equal(low, self.samples[1000:1100].min(axis=1))
        self.assertAlmostEqual(times[0], 1000 / SR)

    def test_empty(self):
        empty = pyramid.build(np.zeros((0, 2), np.float32), SR)
        self.assertEqual(len(empty.query(0, 10, 10)[0]), 0)


def sine(freq, seconds=3.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class Spectrogram(unittest.TestCase):
    A4 = 69

    def brightest_row(self, spec):
        return int(np.argmax(spec.levels[0].astype(np.float64).mean(axis=1)))

    def test_one_column_per_analysis_frame(self):
        y = sine(440.0)
        spec = spectrogram.compute(y, SR)
        self.assertEqual(spec.columns, frame_count(len(y)))
        self.assertEqual(spec.hop, HOP)
        self.assertEqual(spec.rows, spectrogram.OCTAVES * spectrogram.BINS_PER_OCTAVE)

    def test_a_sine_at_a4_is_brightest_in_the_a4_row(self):
        spec = spectrogram.compute(sine(440.0), SR)
        row = self.brightest_row(spec)
        self.assertEqual(row, round(spec.row_of(self.A4)))
        # the middle row of the semitone: a row on each side belongs to it too
        self.assertEqual(round(spec.midi_of(row - 1)), self.A4)
        self.assertEqual(round(spec.midi_of(row + 1)), self.A4)

    def test_a_tuning_offset_moves_the_rows_with_the_pitch(self):
        tuning = 0.3                                    # fractions of a semitone
        detuned = 440.0 * 2 ** (tuning / 12)
        plain = spectrogram.compute(sine(detuned), SR)
        tuned = spectrogram.compute(sine(detuned), SR, tuning=tuning)
        self.assertEqual(self.brightest_row(tuned), round(plain.row_of(self.A4)))
        self.assertNotEqual(self.brightest_row(plain), round(plain.row_of(self.A4)))
        self.assertAlmostEqual(tuned.midi_of(self.brightest_row(tuned)), self.A4 + tuning, places=6)

    def test_low_sample_rate_keeps_the_rows_that_fit(self):
        spec = spectrogram.compute(sine(440.0, 2.0, 16000), 16000)
        self.assertLess(spec.rows, spectrogram.OCTAVES * spectrogram.BINS_PER_OCTAVE)
        top = float(spectrogram.midi_to_hz(spec.midi_of(spec.rows - 1)))
        self.assertLess(top, 8000)
        self.assertEqual(self.brightest_row(spec), round(spec.row_of(self.A4)))

    def test_view_is_cut_to_the_range_and_coarser_when_zoomed_out(self):
        y = sine(440.0, 60.0)
        spec = spectrogram.compute(y, SR)
        self.assertGreater(len(spec.levels), 1)
        image, start, column = spec.view(10.0, 11.0, 800)
        self.assertAlmostEqual(column, HOP / SR)
        self.assertLessEqual(start, 10.0)
        self.assertGreaterEqual(start + image.shape[1] * column, 11.0)
        self.assertLess(image.shape[1], 200)
        image, start, column = spec.view(0.0, 60.0, 400)
        self.assertGreater(column, HOP / SR)
        self.assertLessEqual(image.shape[1], 2 * spectrogram.COARSEST)

    def test_note_names(self):
        self.assertEqual(spectrogram.note_name(69), "A4")
        self.assertEqual(spectrogram.note_name(24), "C1")
        self.assertAlmostEqual(float(spectrogram.hz_to_midi(440.0)), 69.0)


class FakeTime:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class ClockTest(unittest.TestCase):
    def test_audible_sample_from_block_time_and_stream_time(self):
        now = FakeTime()
        clock = Clock(48000, now)
        self.assertEqual(clock.audible(123.0), 123.0)       # nothing played yet
        clock.mark(48000, dac_time=10.0, floor=0)
        now.t = 10.0
        self.assertAlmostEqual(clock.audible(0), 48000)
        now.t = 10.25                                       # between blocks the clock carries on
        self.assertAlmostEqual(clock.audible(0), 48000 + 12000)

    def test_before_a_block_is_heard_the_position_holds_at_the_floor(self):
        now = FakeTime()
        clock = Clock(48000, now)
        clock.mark(48000, dac_time=10.1, floor=48000)       # handed over 100 ms before it sounds
        now.t = 10.0
        self.assertEqual(clock.audible(0), 48000)
        now.t = 10.2
        self.assertAlmostEqual(clock.audible(0), 48000 + 4800)

    def test_offset_moves_the_playhead_back(self):
        now = FakeTime()
        clock = Clock(48000, now, offset_ms=100.0)
        clock.mark(48000, dac_time=10.0, floor=0)
        now.t = 10.5
        self.assertAlmostEqual(clock.audible(0), 48000 + 24000 - 4800)


def ramp(n=SR * 2):
    """Audio whose value says where it is: sample i of both channels is i / n."""
    y = (np.arange(n, dtype=np.float32) / n)[:, None]
    return np.ascontiguousarray(np.repeat(y, 2, axis=1))


class EngineTest(unittest.TestCase):
    BLOCK = 512

    def setUp(self):
        self.audio = ramp()
        self.n = len(self.audio)
        self.engine = Engine()
        self.engine.load(self.audio, SR)
        self.now = FakeTime()
        self.engine.clock = Clock(SR, self.now)
        self.out = np.zeros((self.BLOCK, 2), dtype=np.float32)
        self.dac = 0.0

    def render(self):
        self.engine.render(self.out, self.BLOCK, self.dac)
        self.dac += self.BLOCK / SR
        return self.out.copy()

    def test_silent_until_played_then_the_cursor_advances(self):
        self.assertFalse(self.render().any())
        self.engine.play()
        first = self.render()
        fade = int(FADE_SECONDS * SR)
        np.testing.assert_array_equal(first[fade:], self.audio[fade:self.BLOCK])     # after the fade in
        self.assertLess(abs(float(first[0, 0])), 1e-6)
        second = self.render()
        np.testing.assert_array_equal(second, self.audio[self.BLOCK:2 * self.BLOCK])
        self.assertEqual(self.engine._cursor, 2 * self.BLOCK)

    def test_pause_fades_out_and_keeps_the_place(self):
        self.engine.play()
        self.render()
        self.engine.pause()
        block = self.render()
        fade = int(FADE_SECONDS * SR)
        self.assertTrue(block[:fade - 1].any())
        self.assertFalse(block[fade:].any())
        self.assertFalse(self.render().any())
        self.assertEqual(self.engine.position(), self.BLOCK + fade)     # paused: the cursor exactly

    def test_seek_while_paused_is_immediate(self):
        self.engine.seek(30000)
        self.assertEqual(self.engine.position(), 30000)
        self.render()
        self.assertEqual(self.engine.position(), 30000)
        self.engine.play()
        block = self.render()
        np.testing.assert_array_equal(block[-1], self.audio[30000 + self.BLOCK - 1])

    def test_seek_while_playing_fades_out_and_in(self):
        self.engine.play()
        self.render()
        self.engine.seek(40000)
        self.assertEqual(self.engine.position(), 40000)        # shown at once
        block = self.render()
        fade = int(FADE_SECONDS * SR)
        # the first samples are the old place fading out, the rest the new place
        self.assertLess(float(block[fade - 1, 0]), float(self.audio[self.BLOCK + fade - 1, 0]) * 0.1)
        np.testing.assert_array_equal(block[2 * fade:], self.audio[40000 + fade:40000 + self.BLOCK - fade])
        self.assertEqual(self.engine._cursor, 40000 + self.BLOCK - fade)
        # the clock places the target where the new audio starts in the block
        self.now.t = self.dac - self.BLOCK / SR + fade / SR
        self.assertAlmostEqual(self.engine.position(), 40000, delta=1.0)

    def test_position_follows_the_clock_not_the_cursor(self):
        self.engine.play()
        self.render()                       # block 0 is heard at t = 0
        self.render()                       # block 1 at t = BLOCK / SR
        self.now.t = 0.5 * self.BLOCK / SR  # half way through block 0
        self.assertAlmostEqual(self.engine.position(), 0.5 * self.BLOCK, delta=1.0)
        self.now.t = -1.0                   # before anything is heard: held at the start
        self.assertEqual(self.engine.position(), 0.0)
        self.now.t = 1.5 * self.BLOCK / SR
        self.assertAlmostEqual(self.engine.position(), 1.5 * self.BLOCK, delta=1.0)
        self.assertEqual(self.engine._cursor, 2 * self.BLOCK)

    def test_end_of_track_stops_with_the_cursor_at_the_end(self):
        self.engine.seek(self.n - 700)
        self.engine.play()
        self.render()
        last = self.render()
        self.assertFalse(last[700 - self.BLOCK:].any())
        self.assertFalse(self.engine.playing)
        self.assertEqual(self.engine.position(), self.n)
        self.assertFalse(self.render().any())
        self.engine.play()                  # from the end, play starts again from the start
        self.render()
        self.assertEqual(self.engine._cursor, self.BLOCK)

    def test_scrub_plays_a_grain_per_move_and_nothing_at_rest(self):
        grain = int(GRAIN_SECONDS * SR)
        self.engine.scrub(20000)
        self.assertEqual(self.engine.position(), 20000)
        heard = np.concatenate([self.render() for _ in range(grain // self.BLOCK + 2)])
        sounding = np.flatnonzero(np.abs(heard[:, 0]) > 0)
        self.assertGreater(len(sounding), grain - 4)
        self.assertLessEqual(len(sounding), grain)
        middle = sounding[len(sounding) // 2]
        # windowed audio from the place of the drag
        self.assertAlmostEqual(float(heard[middle, 0]), float(self.audio[20000 + middle, 0]), delta=0.02)
        self.assertLess(abs(float(heard[sounding[0], 0])), 0.01)
        self.assertFalse(self.render().any())               # the drag rests: silence
        self.engine.scrub(26000)                            # it moves again: another grain
        self.assertTrue(self.render().any())
        self.assertEqual(self.engine.position(), 26000)     # and the cursor went with it

    def test_scrub_while_playing_is_a_seek(self):
        self.engine.play()
        self.render()
        self.engine.scrub(50000)
        self.render()
        self.assertTrue(self.engine.playing)
        self.assertEqual(self.engine._cursor, 50000 + self.BLOCK - int(FADE_SECONDS * SR))

    def test_gain(self):
        self.engine.seek(self.n // 2)
        self.engine.play()
        self.render()
        self.engine.set_gain(0.5)
        block = self.render()
        at = self.n // 2 + self.BLOCK
        np.testing.assert_allclose(block, 0.5 * self.audio[at:at + self.BLOCK], rtol=1e-6)

    def test_positions_are_samples_of_the_file_when_the_device_rate_differs(self):
        self.engine._resample(48000)
        self.assertEqual(self.engine.play_rate, 48000)
        self.assertEqual(self.engine.samples, self.n)
        self.engine.seek(SR)                                # one second of the file
        self.assertEqual(self.engine._cursor, 48000)
        self.assertAlmostEqual(self.engine.position(), SR, delta=1.0)

    def test_nothing_loaded(self):
        engine = Engine()
        engine.play()
        self.assertFalse(engine.playing)
        engine.render(self.out, self.BLOCK, 0.0)
        self.assertFalse(self.out.any())
        self.assertEqual(engine.position(), 0.0)


if __name__ == "__main__":
    unittest.main()
