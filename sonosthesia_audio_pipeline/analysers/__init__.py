"""Built-in analysers, registered in dependency order."""
from ..registry import register
from .alignment import ScoreAlignment
from .beats import BeatThis, LibrosaBeats
from .drums import DrumHits
from .features import Features
from .layers import Layers
from .metre import Metre
from .onsets import Onsets
from .pitch import StemPitch
from .rhythm import Rhythm

EVERY = ("fast", "standard", "full")
MUSICAL = ("standard", "full")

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
