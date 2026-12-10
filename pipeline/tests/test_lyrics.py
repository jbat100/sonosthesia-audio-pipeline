"""Stage 5: lyrics from a file with times, and from recognition on a vocal stem."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

import synth
from sonosthesia_audio_pipeline import analysers  # noqa: F401
from sonosthesia_audio_pipeline import config
from sonosthesia_audio_pipeline.__main__ import main
from sonosthesia_audio_pipeline.analysers import lyrics, semantic
from sonosthesia_audio_pipeline.cache import ArtifactCache
from sonosthesia_audio_pipeline.reader import XasFile
from sonosthesia_audio_pipeline.registry import AnalysisError, Context, run_analysers

SPEECH = Path(__file__).parent / "data" / "speech.ogg"      # a synthetic voice, 16 kHz
SPOKEN = "silver rivers running under the frozen city nobody remembers the color of the morning".split()
SMALL = "openai/whisper-tiny"


def models_at_hand() -> bool:
    """True when the `full` profile can run without downloading anything."""
    if importlib.util.find_spec("transformers") is None or importlib.util.find_spec("beat_this") is None:
        return False
    try:
        from huggingface_hub import try_to_load_from_cache
        return all(isinstance(try_to_load_from_cache(name, "config.json"), str)
                   for name in (SMALL, semantic.CHECKPOINT))
    except Exception:
        return False


LRC = """[ti:A song]
[ar:Someone]
[00:02.00]First line here
[00:04.50][00:11.00]Chorus line
[00:07.00]
[00:13.00]<00:13.00>Silver <00:13.60>rivers <00:14.10>running
"""


class Functions(unittest.TestCase):
    def test_lines_of_a_lyrics_file(self):
        lines, words = lyrics.parse_lrc(LRC, 60.0)
        self.assertEqual([text for _, _, text in lines],
                         ["First line here", "Chorus line", "Chorus line", "Silver rivers running"])
        np.testing.assert_allclose([s for s, _, _ in lines], [2.0, 4.5, 11.0, 13.0])
        # a line ends where the next starts; a time with no text ends the line before it
        np.testing.assert_allclose([e for _, e, _ in lines], [4.5, 7.0, 13.0, 23.0])
        self.assertEqual([(text, line) for _, _, text, line in words],
                         [("Silver", 3), ("rivers", 3), ("running", 3)])
        np.testing.assert_allclose([(s, e) for s, e, _, _ in words], [(13.0, 13.6), (13.6, 14.1), (14.1, 16.1)])

    def test_offset_and_end_of_track(self):
        lines, _ = lyrics.parse_lrc("[offset:500]\n[00:10.00]Early\n[00:20.00]Late\n[01:30.00]Beyond", 25.0)
        self.assertEqual([(s, e, text) for s, e, text in lines], [(9.5, 19.5, "Early"), (19.5, 25.0, "Late")])
        self.assertEqual(lyrics.parse_lrc("no times here\n[ar:Someone]", 60.0), ([], []))
        lines, _ = lyrics.parse_lrc("[00:01:50]Colon for hundredths", 60.0)
        self.assertEqual(lines[0][0], 1.5)

    def test_split_into_lines(self):
        words = [(0.0, 0.4, "One"), (0.5, 0.9, "two."), (1.0, 1.2, "Three"), (2.5, 2.9, "four"),
                 (3.0, 3.2, 'five?"'), (3.3, 3.5, "six")]
        self.assertEqual(lyrics.split_lines(words), [0, 0, 1, 2, 2, 3])
        run = [(k * 0.3, k * 0.3 + 0.2, "la") for k in range(30)]
        self.assertEqual(lyrics.split_lines(run, most=12), [k // 12 for k in range(30)])
        self.assertEqual(lyrics.split_lines([]), [])

    def test_trim_to_sound(self):
        sounding = np.zeros(100, dtype=bool)
        sounding[30:50] = True
        start, end = lyrics.trim_to_sound(0.0, 0.8, sounding, 0.01)        # stretched over the silence before
        self.assertAlmostEqual(start, 0.30)
        self.assertAlmostEqual(end, 0.50)
        np.testing.assert_allclose(lyrics.trim_to_sound(0.35, 0.45, sounding, 0.01), (0.35, 0.45))
        self.assertIsNone(lyrics.trim_to_sound(0.6, 0.9, sounding, 0.01))  # a word nobody sang


class FromFile(unittest.TestCase):
    def test_lyrics_file_beside_the_track(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            y, _ = synth.progression(["C", "G", "Am", "F"] * 3, drums=False)
            audio = folder / "song.wav"
            synth.write(audio, y)
            (folder / "song.lrc").write_text(LRC, encoding="utf-8")
            out = folder / "song.xas"
            args = ["-o", str(out), "--stems", "none", "-q", "--cache", str(folder / "cache")]
            self.assertEqual(main(["analyse", str(audio)] + args), 0)
            x = XasFile(out)
            lines = x.events("vocals.lines")
            self.assertEqual(lines.label_names(), ["First line here", "Chorus line", "Chorus line",
                                                   "Silver rivers running"])
            self.assertEqual(lines.source, "supplied")
            np.testing.assert_array_equal(lines.attributes["words"], [0, 0, 0, 3])
            self.assertEqual(x.segment_at("vocals.lines", 5.0)["label"], "Chorus line")
            self.assertIsNone(x.segment_at("vocals.lines", 8.0))
            words = x.events("vocals.words")
            self.assertEqual(words.label_names(), ["Silver", "rivers", "running"])
            np.testing.assert_array_equal(words.attributes["line"], [3, 3, 3])
            np.testing.assert_array_equal(words.attributes["index"], [0, 1, 2])
            meta = x.descriptor["metadata"]["lyrics"]
            self.assertEqual((meta["source"], meta["lines"], meta["words"]), ("supplied", 4, 3))
            self.assertEqual(meta["text"].splitlines()[0], "First line here")
            # a file named in the corrections replaces the one beside the track
            (folder / "other.lrc").write_text("[00:03.00]Another text", encoding="utf-8")
            (folder / "song.xan.toml").write_text("\n".join(["[lyrics]", 'file = "other.lrc"', ""]),
                                                  encoding="utf-8")
            self.assertEqual(main(["analyse", str(audio)] + args), 0)
            self.assertEqual(XasFile(out).events("vocals.lines").label_names(), ["Another text"])
            (folder / "song.xan.toml").write_text("\n".join(["[lyrics]", 'file = "missing.lrc"', ""]),
                                                  encoding="utf-8")
            with self.assertRaises(AnalysisError):
                run_analysers(Context(audio, config.load(audio, verbose=False, stems="none"),
                                      ArtifactCache(folder / "cache")))

    def test_no_lyrics_without_a_file_or_a_voice(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            y, _ = synth.progression(["C", "G"] * 2, drums=False)
            audio = folder / "song.wav"
            synth.write(audio, y)
            ctx = run_analysers(Context(audio, config.load(audio, verbose=False, stems="none"),
                                        ArtifactCache(folder / "cache")))
            self.assertIsNone(ctx.events("vocals.lines"))
            self.assertNotIn("lyrics", ctx.metadata())


@unittest.skipUnless(models_at_hand() and SPEECH.is_file(),
                     "needs beat_this, transformers, and the Whisper and CLAP models in the local cache")
class Recognised(unittest.TestCase):
    def test_words_of_a_vocal_stem(self):
        from scipy import signal as sps
        speech, rate = sf.read(str(SPEECH), dtype="float32")
        sr, at = 44100, 4.0
        speech = sps.resample_poly(speech, sr, rate).astype(np.float32)
        loud = np.flatnonzero(np.abs(speech) > 0.02)
        first, last = at + loud[0] / sr, at + loud[-1] / sr
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            stems, _ = synth.band(bars=8)
            voice = np.zeros_like(stems["drums"])
            synth.place(voice, speech, at, sr)
            stems["vocals"] = voice
            audio = synth.write_band(folder, "song", stems)
            (folder / "sonosthesia.toml").write_text("\n".join([
                '[options."lyrics.words"]', f'checkpoint = "{SMALL}"', 'language = "en"', ""]),
                encoding="utf-8")
            cache = ArtifactCache(folder / "cache")
            # the standard profile does not listen for words
            ctx = run_analysers(Context(audio, config.load(audio, verbose=False), cache))
            self.assertIsNone(ctx.events("vocals.words"))
            ctx = run_analysers(Context(audio, config.load(audio, verbose=False, profile="full"), cache))
            words = ctx.events("vocals.words")
            heard = [w.lower().strip(".,?!") for w in words.label_names()]
            self.assertGreaterEqual(len(set(heard) & set(SPOKEN)), 10, heard)
            self.assertTrue(np.all(np.diff(words.start) >= 0))
            self.assertAlmostEqual(float(words.start[0]), first, delta=0.25)
            self.assertAlmostEqual(float(words.end[-1]), last, delta=0.4)
            self.assertLess(float(words.duration.max()), 1.5)
            lines = ctx.events("vocals.lines")
            self.assertEqual(len(lines), 2)                      # two sentences
            self.assertEqual(int(lines.attributes["words"].sum()), len(words))
            meta = ctx.metadata()["lyrics"]
            self.assertEqual((meta["source"], meta["stem"], meta["model"]), ("recognised", "vocals", SMALL))
            self.assertIn("frozen", meta["text"].lower())


if __name__ == "__main__":
    unittest.main()
