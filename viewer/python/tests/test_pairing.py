"""Pairing: the audio for an XAS file and the reverse, and the missing cases."""
import tempfile
import unittest
from pathlib import Path

from sonosthesia_audio_viewer import pairing


class Pairing(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.dir = Path(self._dir.name)

    def tearDown(self):
        self._dir.cleanup()

    def touch(self, name) -> Path:
        path = self.dir / name
        path.write_bytes(b"")
        return path

    def test_xas_from_audio(self):
        audio, xas = self.touch("Track.mp3"), self.touch("Track.xas")
        pair = pairing.resolve([audio])
        self.assertEqual((pair.audio, pair.xas, pair.note), (audio, xas, ""))

    def test_audio_from_xas_is_the_file_named_in_the_descriptor(self):
        xas = self.touch("Baked.xas")
        self.touch("Baked.wav")                     # same name, but not the one named
        named = self.touch("Original.flac")
        pair = pairing.resolve([xas], lambda p: {"source": {"file": "Original.flac"}})
        self.assertEqual((pair.audio, pair.xas, pair.note), (named, xas, ""))

    def test_audio_from_xas_falls_back_on_the_name_of_the_xas_file(self):
        xas, audio = self.touch("Renamed.xas"), self.touch("Renamed.wav")
        pair = pairing.resolve([xas], lambda p: {"source": {"file": "Gone.wav"}})
        self.assertEqual(pair.audio, audio)

    def test_explicit_pair_in_either_order(self):
        audio, xas = self.touch("Track.mp3"), self.touch("Other.xas")
        for paths in ([audio, xas], [xas, audio]):
            pair = pairing.resolve(paths)
            self.assertEqual((pair.audio, pair.xas, pair.note), (audio, xas, ""))

    def test_missing_xas(self):
        audio = self.touch("Alone.wav")
        pair = pairing.resolve([audio])
        self.assertEqual((pair.audio, pair.xas), (audio, None))
        self.assertIn("Alone.xas", pair.note)

    def test_missing_audio(self):
        xas = self.touch("Alone.xas")
        pair = pairing.resolve([xas], lambda p: {"source": {"file": "Alone.mp3"}})
        self.assertEqual((pair.audio, pair.xas), (None, xas))
        self.assertIn("Alone.mp3", pair.note)

    def test_unreadable_descriptor_still_gives_the_xas(self):
        xas = self.touch("Broken.xas")

        def refuse(path):
            raise ValueError("truncated XAS header")
        pair = pairing.resolve([xas], refuse)
        self.assertEqual((pair.audio, pair.xas), (None, xas))

    def test_refusals(self):
        audio, xas = self.touch("a.wav"), self.touch("a.xas")
        cases = ([audio, self.touch("b.wav")], [xas, self.touch("b.xas")],
                 [self.touch("notes.txt")], [self.dir / "absent.wav"], [audio, xas, audio])
        for paths in cases:
            with self.assertRaises(pairing.PairingError):
                pairing.resolve(paths)

    def test_nothing(self):
        pair = pairing.resolve([])
        self.assertEqual((pair.audio, pair.xas), (None, None))


if __name__ == "__main__":
    unittest.main()
