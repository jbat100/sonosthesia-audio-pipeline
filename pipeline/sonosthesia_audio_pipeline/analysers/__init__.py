"""Built-in analysers, registered in dependency order."""
from ..registry import register
from .alignment import ScoreAlignment
from .beats import BeatThis, LibrosaBeats
from .director import Director
from .drums import DrumHits
from .features import Features
from .harmony import Harmony
from .layers import Layers
from .lyrics import Lyrics
from .metre import Metre
from .mood import Mood
from .onsets import Onsets
from .pitch import StemPitch
from .rhythm import Rhythm
from .semantic import ClapEmbedding, ClapSemantics
from .structure import Structure

EVERY = ("fast", "standard", "full")
MUSICAL = ("standard", "full")
FULL = ("full",)

register(Features(), profiles=EVERY)
register(Onsets(), profiles=EVERY)
register(BeatThis(), profiles=MUSICAL, rank=0)
register(LibrosaBeats(), profiles=MUSICAL, rank=1)
register(Metre(), profiles=MUSICAL)
register(ScoreAlignment(), profiles=MUSICAL)
register(DrumHits(), profiles=MUSICAL)
register(Layers(), profiles=MUSICAL)
register(Rhythm(), profiles=MUSICAL)
register(StemPitch(), profiles=MUSICAL)
register(Structure(), profiles=MUSICAL)
register(Harmony(), profiles=MUSICAL)
register(Director(), profiles=MUSICAL)
register(Mood(), profiles=MUSICAL)
register(Lyrics(), profiles=MUSICAL)
register(ClapEmbedding(), profiles=FULL)
register(ClapSemantics(), profiles=FULL)
