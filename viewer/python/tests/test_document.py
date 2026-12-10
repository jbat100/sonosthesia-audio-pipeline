"""The document: loading, the checks, the summary, the layout of the pages
and the readout in musical time, on files made by the pipeline."""
import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

import fixtures
from sonosthesia_audio_pipeline.__main__ import main as pipeline
from sonosthesia_audio_pipeline.reader import XasFile
from sonosthesia_audio_viewer import document, layout, musicaltime, summary
from sonosthesia_audio_viewer.document import CONTINUOUS, POINT, SEGMENT


def inspect(path) -> list:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        pipeline(["inspect", str(path)])
    return [line.strip() for line in out.getvalue().splitlines()]


class Loading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio_path, cls.xas_path = fixtures.standard()
        cls.xas = document.load_xas(cls.xas_path)

    def test_every_stream_is_decoded_as_the_reader_gives_it(self):
        reader = XasFile(self.xas_path)
        names = [s["name"] for s in reader.signals()]
        self.assertEqual(list(self.xas.signals), names)
        for name in ("mix.loudness", "bar.bars", "drums.hits", "harmony.chroma"):
            signal = self.xas.get(name)
            track = reader.track(name)
            if signal.kind == CONTINUOUS:
                np.testing.assert_array_equal(signal.values, track.get(name))
                self.assertEqual(len(signal.times), len(signal.values))
            else:
                np.testing.assert_array_equal(signal.track.start, track.start)
        self.assertEqual(self.xas.get("bar.bars").kind, SEGMENT)
        self.assertEqual(self.xas.get("drums.hits").kind, POINT)
        self.assertEqual(self.xas.get("harmony.chroma").dimension, 12)
        self.assertEqual(self.xas.duration_ticks, round(reader.duration * reader.sample_rate))
        self.assertEqual(self.xas.stems, ["bass", "drums", "melody"])

    def test_the_file_can_be_rewritten_while_it_is_shown(self):
        # every stream is in memory and no handle is held: the file can go
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "song.xas"
            shutil.copy(self.xas_path, copy)
            xas = document.load_xas(copy)
            copy.unlink()
            self.assertGreater(len(xas.get("mix.loudness").values), 0)
            self.assertEqual(xas.reader.segment_at("bar.bars", 3.0)["index"],
                             self.xas.reader.segment_at("bar.bars", 3.0)["index"])

    def test_not_an_xas_file_gives_the_reader_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.xas"
            bad.write_bytes(b"XAS1" + b"\0" * 200)
            with self.assertRaises(ValueError) as caught:
                document.load_xas(bad)
            self.assertIn("not an XAS v2 file", str(caught.exception))

    def test_checksums_are_verified_apart(self):
        self.assertIsNone(document.verify(self.xas_path))
        with tempfile.TemporaryDirectory() as tmp:
            damaged = Path(tmp) / "damaged.xas"
            data = bytearray(self.xas_path.read_bytes())
            data[len(data) // 2] ^= 0xFF
            damaged.write_bytes(bytes(data))
            document.load_xas(damaged)                      # opens: the first picture does not wait
            self.assertIn("CRC", document.verify(damaged))

    def test_audio_is_decoded_as_the_analysis_decoded_it(self):
        audio = document.load_audio(self.audio_path, *document.audio_part(self.xas))
        self.assertEqual(audio.samples.shape, (self.xas.duration_ticks, 2))
        self.assertEqual(audio.samples.dtype, np.float32)
        self.assertTrue(audio.samples.flags.c_contiguous)
        self.assertEqual(audio.channels, 1)
        np.testing.assert_array_equal(audio.samples[:, 0], audio.samples[:, 1])
        self.assertEqual(audio.sha256, self.xas.source["sha256"])

    def test_long_audio_is_refused_with_a_clear_message(self):
        with self.assertRaises(document.AudioTooLong) as caught:
            document.load_audio(self.audio_path, expected=document.MAX_AUDIO_SECONDS + 60.0)
        self.assertIn("minutes", str(caught.exception))


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio_path, cls.xas_path = fixtures.fast()
        cls.xas = document.load_xas(cls.xas_path)
        cls.audio = document.load_audio(cls.audio_path)

    def failed(self, audio) -> list:
        return [c.key for c in document.run_checks(self.xas, audio) if not c.ok]

    def changed(self, **fields):
        values = dict(path=self.audio.path, samples=self.audio.samples,
                      sample_rate=self.audio.sample_rate, sha256=self.audio.sha256,
                      channels=self.audio.channels)
        values.update(fields)
        return document.AudioData(**values)

    def test_the_audio_that_was_analysed_passes(self):
        checks = document.run_checks(self.xas, self.audio)
        self.assertEqual([c.key for c in checks], ["hash", "rate", "length"])
        self.assertTrue(all(c.ok for c in checks))

    def test_each_mismatch_is_reported(self):
        self.assertEqual(self.failed(self.changed(sha256="0" * 64)), ["hash"])
        self.assertEqual(self.failed(self.changed(sample_rate=48000)), ["rate"])
        self.assertEqual(self.failed(self.changed(samples=self.audio.samples[:-100])), ["length"])

    def test_messages_and_the_banner(self):
        doc = document.Document(xas=self.xas)
        doc.audio = self.changed(sha256="0" * 64, sample_rate=48000)
        doc.refresh_checks()
        text = " ".join(doc.problems())
        self.assertIn("another version of this audio", text)
        self.assertIn("another sample rate", text)
        doc.set_checksums("chunk CRC mismatch (stream 3)")
        self.assertIn("damaged", " ".join(doc.problems()))
        doc.refresh_checks()                                # the checksum result is kept
        self.assertIn("checksums", [c.key for c in doc.checks])

    def test_nothing_to_check_without_both_sides(self):
        self.assertEqual(document.run_checks(self.xas, None), [])
        self.assertEqual(document.run_checks(None, self.audio), [])


class Summary(unittest.TestCase):
    def test_matches_inspect(self):
        for made in (fixtures.fast, fixtures.standard):
            _, path = made()
            xas = document.load_xas(path)
            printed = inspect(path)
            header = dict(summary.header(xas))
            first = printed[1]
            for fact in (header["Format"], header["Duration"], header["Sample rate"]):
                self.assertIn(fact, first)
            self.assertIn(f"{len(xas.descriptor['streams'])} streams", first)
            self.assertIn(f"tool {header['Tool']}  profile {header['Profile']}  "
                          f"licence mode {header['Licence mode']}", printed)
            worded = [summary.inspect_line(key, text) for key, text in summary.metadata(xas)
                      if key in ("metre", "structure", "harmony", "mood", "lyrics", "alignment")]
            for line in worded:
                self.assertIn(line, printed)
            analysers = [line for line in printed if line.startswith("analyser ")]
            self.assertEqual(len(summary.analysers(xas)), len(analysers))
            for (capability, name, version, licence, _), line in zip(summary.analysers(xas), analysers):
                self.assertEqual(line.split()[1:4], [capability, name, version])
                self.assertIn(f"[{licence}]", line)
            streams = [line.split()[1] for line in printed if line[:2] in ("~ ", ": ")]
            self.assertEqual([row[0] for row in summary.streams(xas)], streams)

    def test_the_standard_file_has_its_metadata_lines(self):
        _, path = fixtures.standard()
        keys = [key for key, _ in summary.metadata(document.load_xas(path))]
        for key in ("metre", "structure", "harmony", "mood"):
            self.assertIn(key, keys)

    def test_metadata_from_another_tool_is_shown_as_it_is(self):
        _, path = fixtures.fast()
        xas = document.load_xas(path)
        xas.descriptor["metadata"]["metre"] = {"source": "estimated", "odd": 1}
        self.assertIn(("metre", '{"source": "estimated", "odd": 1}'), summary.metadata(xas))


class Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fast = document.load_xas(fixtures.fast()[1])
        cls.standard = document.load_xas(fixtures.standard()[1])

    def pages(self, xas, state=None):
        return {page.name: page for page in layout.build_pages(xas, state or layout.ViewState())}

    def test_a_fast_file_lists_only_the_pages_it_has(self):
        self.assertEqual(list(self.pages(self.fast)), ["Overview", "Signal", "Onsets", "All"])

    def test_a_standard_file_lists_the_sector_pages(self):
        self.assertEqual(list(self.pages(self.standard)),
                         ["Overview", "Signal", "Onsets", "Time", "Layers", "Drums", "Pitch",
                          "Structure", "Harmony", "Direction", "Mood", "Baked", "All"])

    def test_lanes_of_the_pages(self):
        pages = self.pages(self.standard)

        def lanes(name):
            return {lane.title: [(l.renderer, l.signal) for l in lane.layers]
                    for lane in pages[name].lanes}

        overview = lanes("Overview")
        self.assertEqual(list(overview)[:3], ["waveform", "spectrogram", "loudness"])
        self.assertEqual(overview["structure"], [("bands", "structure.sections"),
                                                 ("bands", "structure.roles")])
        self.assertEqual(overview["layers"], [("gates", f"{s}.active")
                                              for s in ("bass", "drums", "melody")])
        self.assertEqual(overview["bars and tempo"], [("bands", "bar.bars"), ("curve", "pulse.tempo")])
        signal = lanes("Signal")
        self.assertEqual(len(signal["bands"]), 7)
        self.assertEqual(signal["brightness, spread, rolloff"][0], ("spectrogram", None))
        self.assertEqual(signal["spectrum"], [("heatmap", "mix.spectrum")])
        self.assertEqual(lanes("Time")["phase"],
                         [("position", f"{u}.position") for u in ("bar", "beat", "pulse")])
        self.assertEqual(lanes("Pitch")["notes"],
                         [("spectrogram", None), ("pianoroll", "bass.notes"), ("curve", "bass.pitch")])
        self.assertEqual(lanes("Harmony")["fifths"], [("wrap", "harmony.fifths")])
        self.assertEqual(lanes("Mood")["timbre"], [("trajectory", "timbre.position")])
        self.assertEqual(list(lanes("Layers")), ["bass", "drums", "melody", "count", "changes"])
        self.assertEqual(lanes("Drums")["hits"], [("markers", "drums.hits")])

    def test_per_stem_pages(self):
        state = layout.ViewState()
        pages = self.pages(self.standard, state)
        self.assertEqual(pages["Signal"].stems, ["mix", "bass", "drums", "melody"])
        self.assertEqual(pages["Pitch"].stems, ["bass", "melody"])
        self.assertEqual(pages["Signal"].stem, "mix")
        state.stems["Signal"] = "drums"
        signal = self.pages(self.standard, state)["Signal"]
        self.assertEqual(signal.stem, "drums")
        titles = {lane.title: lane for lane in signal.lanes}
        self.assertEqual(titles["loudness and peak"].signals, ["drums.loudness", "drums.peak"])
        # the spectrogram is that of the mix: a stem has the curves without it
        self.assertNotIn("spectrogram",
                         [l.renderer for l in titles["brightness, spread, rolloff"].layers])
        self.assertNotIn("spectrum", titles)                # the mix only
        state.stems["Signal"] = "gone"                      # no longer in the file
        self.assertEqual(self.pages(self.standard, state)["Signal"].stem, "mix")

    def test_the_renderer_is_chosen_from_the_descriptor(self):
        expected = {"mix.loudness": "curve", "mix.spectrum": "heatmap", "harmony.chroma": "heatmap",
                    "bass.active": "step", "harmony.fifths": "wrap", "bar.position": "position",
                    "timbre.position": "trajectory", "mix.onsets": "markers",
                    "drums.hits": "markers", "bass.notes": "pianoroll",
                    "structure.sections": "bands", "bar.bars": "bands", "harmony.key": "bands",
                    "harmony.chords": "bands", "beat.beats": "markers"}
        for name, renderer in expected.items():
            self.assertEqual(layout.renderer_for(self.standard.get(name)), renderer, name)
        known = {layout.CURVE, layout.STEP, layout.WRAP, layout.POSITION, layout.HEATMAP,
                 layout.TRAJECTORY, layout.MARKERS, layout.PIANOROLL, layout.BANDS, layout.TEXT}
        for xas in (self.fast, self.standard):
            for signal in xas.signals.values():
                self.assertIn(layout.renderer_for(signal), known, signal.name)

    def test_lyrics_are_text(self):
        # segments with about one label each, and labels that are words
        from sonosthesia_audio_pipeline.tracks import EventTrack
        words = [f"word{i}" for i in range(20)]
        track = EventTrack("vocals.words", np.arange(20.0), np.full(20, 0.5), None, np.arange(20),
                           labels=words, semantics="segment")
        entry = {"name": "vocals.words", "labels": words, "semantics": "segment"}
        signal = document.Signal("vocals.words", SEGMENT, "vocals.words", "estimated", entry, entry, track)
        self.assertEqual(layout.renderer_for(signal), layout.TEXT)

    def test_no_stream_is_unreachable(self):
        for xas in (self.fast, self.standard):
            # every stream can be ticked on the "All" page
            listed = [name for _, names in layout.tree(xas) for name in names]
            self.assertEqual(sorted(listed), sorted(xas.signals))
            state = layout.ViewState(ticked=list(xas.signals))
            pages = self.pages(xas, state)
            self.assertEqual(len(pages["All"].lanes), len(xas.signals))
            self.assertEqual(layout.reachable([pages["All"]]), set(xas.signals))
            # and the stem pages reach every signal of every stem
            reached = set()
            for stem in ["mix"] + xas.stems:
                state.stems.update(Signal=stem, Onsets=stem, Pitch=stem)
                reached |= layout.reachable(
                    [p for p in layout.build_pages(xas, state) if p.name != "All"])
            self.assertEqual(set(xas.signals) - reached, set())

    def test_baked_streams_are_drawn_over_their_source(self):
        baked = {lane.title: lane for lane in self.pages(self.standard)["Baked"].lanes}
        self.assertEqual(len(baked), len(self.standard.descriptor["baked"]))
        self.assertEqual(baked["baked.mix.loudness.slow"].signals,
                         ["mix.loudness", "baked.mix.loudness.slow"])
        self.assertEqual(baked["baked.drums.kick"].signals, ["drums.hits", "baked.drums.kick"])
        self.assertEqual(baked["baked.mix.crest"].signals[0], "mix.peak")     # found in an inline recipe
        for lane in baked.values():
            self.assertTrue(all(layer.options.get("fit") for layer in lane.layers))

    def test_choices_are_kept_over_a_reload(self):
        state = layout.ViewState(page="Pitch", stems={"Pitch": "melody", "Signal": "drums"},
                                 ticked=["mix.loudness", "not.there", "bar.bars"])
        state.heights["Onsets/2"] = "level"
        first = self.pages(self.standard, state)
        again = self.pages(document.load_xas(fixtures.standard()[1]), state)   # the file, read again
        self.assertEqual(state.page, "Pitch")
        self.assertEqual(again["Pitch"].stem, "melody")
        self.assertEqual(again["Signal"].stem, "drums")
        self.assertEqual(state.ticked, ["mix.loudness", "bar.bars"])            # what is gone is dropped
        self.assertEqual([lane.title for lane in again["All"].lanes], ["mix.loudness", "bar.bars"])
        onsets = next(lane for lane in again["Onsets"].lanes if lane.title == "onsets")
        self.assertEqual(onsets.layers[0].options["height"], "level")
        self.assertEqual([lane.key for lane in first["Signal"].lanes],
                         [lane.key for lane in again["Signal"].lanes])

    def test_without_an_xas_file_the_audio_is_still_shown(self):
        pages = layout.build_pages(None, layout.ViewState())
        self.assertEqual([p.name for p in pages], ["Overview"])
        self.assertEqual([lane.layers[0].renderer for lane in pages[0].lanes],
                         ["waveform", "spectrogram"])


class MusicalTime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xas = document.load_xas(fixtures.standard()[1])
        cls.metre = musicaltime.Metre(cls.xas)

    def test_bar_beat_and_pulse(self):
        bars = self.xas.get("bar.bars").track
        k = len(bars) // 2
        number = int(bars.attributes["number"][k])
        start, length = float(bars.start[k]), float(bars.duration[k])
        self.assertEqual(self.metre.at(start + 0.001), (number, 1, 1))
        beats = self.xas.get("beat.beats").track.start
        second = float(beats[np.searchsorted(beats, start + 0.01)])
        self.assertEqual(self.metre.at(second + 0.001)[:2], (number, 2))
        self.assertEqual(self.metre.at(start + length - 0.001)[0], number)
        self.assertEqual(self.metre.text(start + 0.001), f"{number}.1.1")
        self.assertIsNone(self.metre.at(-1.0))

    def test_tempo_is_what_the_reader_samples(self):
        self.assertAlmostEqual(self.metre.tempo(5.0), float(self.xas.reader.sample("pulse.tempo", 5.0)))
        self.assertAlmostEqual(self.metre.tempo(5.0), 120.0, delta=1.0)

    def test_without_a_metre_map(self):
        metre = musicaltime.Metre(document.load_xas(fixtures.fast()[1]))
        self.assertFalse(metre.available)
        self.assertEqual(metre.text(1.0), "")
        self.assertIsNone(metre.tempo(1.0))

    def test_now_is_what_the_reader_answers(self):
        rows = dict(musicaltime.now(self.xas, 8.0))
        reader = self.xas.reader
        self.assertEqual(rows["section"], reader.segment_at("structure.sections", 8.0)["label"])
        self.assertEqual(rows["chord"], reader.segment_at("harmony.chords", 8.0)["label"])
        self.assertIn(str(int(reader.segment_at("bar.bars", 8.0)["number"])), rows["bar"])
        present = [s for s in self.xas.stems if float(reader.sample(f"{s}.active", 8.0)) >= 0.5]
        self.assertEqual(rows["layers"], ", ".join(present) if present else "none")

    def test_clock_text(self):
        self.assertEqual(musicaltime.clock_text(72.48), "01:12.480")
        self.assertEqual(musicaltime.clock_text(0), "00:00.000")


if __name__ == "__main__":
    unittest.main()
