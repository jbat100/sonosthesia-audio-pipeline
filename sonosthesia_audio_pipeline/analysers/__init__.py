"""Built-in analysers, registered in dependency order."""
from ..registry import register
from .alignment import ScoreAlignment
from .beats import BeatThis, LibrosaBeats
from .features import Features
from .metre import Metre
from .onsets import Onsets

EVERY = ("fast", "standard", "full")
MUSICAL = ("standard", "full")

register(Features(), profiles=EVERY)
register(Onsets(), profiles=EVERY)
register(BeatThis(), profiles=MUSICAL, rank=0)
register(LibrosaBeats(), profiles=MUSICAL, rank=1)
register(Metre(), profiles=MUSICAL)
register(ScoreAlignment(), profiles=MUSICAL)
