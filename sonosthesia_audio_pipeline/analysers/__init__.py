"""Built-in analysers, registered in dependency order."""
from ..registry import register
from .features import Features
from .onsets import Onsets

register(Features(), profiles=("fast", "standard", "full"))
register(Onsets(), profiles=("fast", "standard", "full"))
