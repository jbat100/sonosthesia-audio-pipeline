"""In-memory track model shared by analysers, the bake stage and writers.

Analysers return tracks; nothing but the writer knows the file format.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np

POINT = "point"
SEGMENT = "segment"


@dataclass
class Component:
    """One named signal inside a continuous track."""
    name: str
    unit: str = ""
    codec: str = "float32"            # float32 | uint16 | uint8
    interpolation: str = "linear"     # linear | step | wrap
    range: Optional[list] = None      # normalisation range; None = computed at bake
    period: Optional[float] = None    # wrap period for interpolation "wrap"
    dimension: int = 1
    monotonic: bool = False
    window: Optional[float] = None    # inherent analysis window in seconds, if any
    alignment: Optional[str] = None
    baked: bool = False
    recipe: Optional[dict] = None
    live: Optional[str] = None        # "yes" | "partly" | "latency" | "no"
    range_from: Optional[str] = None  # take the range of another component

    def describe(self) -> dict:
        out = {"name": self.name, "codec": self.codec,
               "interpolation": self.interpolation}
        for key in ("unit", "range", "period", "window", "alignment", "recipe", "live"):
            value = getattr(self, key)
            if value not in (None, ""):
                out[key] = value
        if self.dimension != 1:
            out["dimension"] = self.dimension
        if self.monotonic:
            out["monotonic"] = True
        if self.baked:
            out["baked"] = True
        return out


@dataclass
class ContinuousTrack:
    """Regularly sampled frames: values[frame, column], columns laid out
    component after component (a component of dimension d takes d columns)."""
    name: str
    period: float
    components: list
    values: np.ndarray
    start: float = 0.0
    source: str = "estimated"
    analyser: str = ""
    export: bool = True
    kind: str = "continuous"

    def __post_init__(self):
        self.values = np.asarray(self.values, dtype=np.float32)
        if self.values.ndim == 1:
            self.values = self.values[:, None]
        width = sum(c.dimension for c in self.components)
        if self.values.shape[1] != width:
            raise ValueError(f"{self.name}: {self.values.shape[1]} columns for {width} declared")

    @classmethod
    def from_signals(cls, name, period, signals, **kwargs):
        """signals: list of (Component, array) pairs."""
        comps = [c for c, _ in signals]
        cols = [np.asarray(a, dtype=np.float32).reshape(len(a), -1) for _, a in signals]
        n = min(len(c) for c in cols)
        return cls(name, period, comps, np.concatenate([c[:n] for c in cols], axis=1), **kwargs)

    @property
    def frames(self) -> int:
        return self.values.shape[0]

    @property
    def times(self) -> np.ndarray:
        return self.start + np.arange(self.frames) * self.period

    def column(self, component_name: str) -> int:
        col = 0
        for c in self.components:
            if c.name == component_name:
                return col
            col += c.dimension
        raise KeyError(component_name)

    def component(self, component_name: str) -> Component:
        for c in self.components:
            if c.name == component_name:
                return c
        raise KeyError(component_name)

    def get(self, component_name: str) -> np.ndarray:
        col = self.column(component_name)
        dim = self.component(component_name).dimension
        return self.values[:, col] if dim == 1 else self.values[:, col:col + dim]


@dataclass
class EventTrack:
    """Point events or non-overlapping segments, sorted by start."""
    name: str
    start: np.ndarray
    duration: Optional[np.ndarray] = None
    channel: Optional[np.ndarray] = None
    label: Optional[np.ndarray] = None
    attributes: dict = field(default_factory=dict)
    channels: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    semantics: str = POINT
    source: str = "estimated"
    analyser: str = ""
    export: bool = True
    live: Optional[str] = None
    kind: str = "event"

    def __post_init__(self):
        self.start = np.asarray(self.start, dtype=np.float64)
        n = len(self.start)
        self.duration = (np.zeros(n) if self.duration is None
                         else np.asarray(self.duration, dtype=np.float64))
        self.channel = (np.zeros(n, dtype=np.uint16) if self.channel is None
                        else np.asarray(self.channel, dtype=np.uint16))
        self.label = (np.zeros(n, dtype=np.uint16) if self.label is None
                      else np.asarray(self.label, dtype=np.uint16))
        self.attributes = {k: np.asarray(v, dtype=np.float32) for k, v in self.attributes.items()}
        for key, arr in [("duration", self.duration), ("channel", self.channel),
                         ("label", self.label), *self.attributes.items()]:
            if len(arr) != n:
                raise ValueError(f"{self.name}: {key} has {len(arr)} items for {n} events")
        order = np.argsort(self.start, kind="stable")
        if not np.array_equal(order, np.arange(n)):
            self._reorder(order)

    def _reorder(self, order):
        self.start = self.start[order]
        self.duration = self.duration[order]
        self.channel = self.channel[order]
        self.label = self.label[order]
        self.attributes = {k: v[order] for k, v in self.attributes.items()}

    def __len__(self):
        return len(self.start)

    @property
    def end(self) -> np.ndarray:
        return self.start + self.duration

    def select(self, mask) -> "EventTrack":
        mask = np.asarray(mask)
        return EventTrack(self.name, self.start[mask], self.duration[mask], self.channel[mask],
                          self.label[mask], {k: v[mask] for k, v in self.attributes.items()},
                          list(self.channels), list(self.labels), self.semantics, self.source,
                          self.analyser, self.export, self.live)

    def channel_index(self, name: str) -> int:
        return self.channels.index(name)

    def of_channel(self, name: str) -> "EventTrack":
        return self.select(self.channel == self.channel_index(name))

    def label_names(self) -> list:
        return [self.labels[i] if i < len(self.labels) else "" for i in self.label]


@dataclass
class Metadata:
    """Named scalars, strings and small lists destined for the descriptor."""
    name: str
    values: dict
    analyser: str = ""
    export: bool = True
    kind: str = "metadata"


def _component_from_dict(d: dict) -> Component:
    return Component(**d)


def save_tracks(path: Path, tracks: list) -> None:
    """Store a list of tracks as one .npz (arrays) with a JSON manifest."""
    arrays, manifest = {}, []
    for i, t in enumerate(tracks):
        if isinstance(t, ContinuousTrack):
            arrays[f"t{i}_values"] = t.values
            manifest.append({"kind": "continuous", "name": t.name, "period": t.period,
                             "start": t.start, "source": t.source, "analyser": t.analyser,
                             "export": t.export,
                             "components": [asdict(c) for c in t.components]})
        elif isinstance(t, EventTrack):
            arrays[f"t{i}_start"] = t.start
            arrays[f"t{i}_duration"] = t.duration
            arrays[f"t{i}_channel"] = t.channel
            arrays[f"t{i}_label"] = t.label
            for k, v in t.attributes.items():
                arrays[f"t{i}_attr_{k}"] = v
            manifest.append({"kind": "event", "name": t.name, "channels": t.channels,
                             "labels": t.labels, "semantics": t.semantics, "source": t.source,
                             "analyser": t.analyser, "export": t.export, "live": t.live,
                             "attributes": list(t.attributes)})
        elif isinstance(t, Metadata):
            manifest.append({"kind": "metadata", "name": t.name, "values": t.values,
                             "analyser": t.analyser, "export": t.export})
        else:
            raise TypeError(type(t))
    arrays["manifest"] = np.frombuffer(json.dumps(manifest).encode("utf-8"), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def load_tracks(path: Path) -> list:
    with np.load(path) as data:
        manifest = json.loads(bytes(data["manifest"]).decode("utf-8"))
        out = []
        for i, m in enumerate(manifest):
            if m["kind"] == "continuous":
                out.append(ContinuousTrack(
                    m["name"], m["period"], [_component_from_dict(c) for c in m["components"]],
                    data[f"t{i}_values"], m["start"], m["source"], m["analyser"], m["export"]))
            elif m["kind"] == "event":
                out.append(EventTrack(
                    m["name"], data[f"t{i}_start"], data[f"t{i}_duration"],
                    data[f"t{i}_channel"], data[f"t{i}_label"],
                    {k: data[f"t{i}_attr_{k}"] for k in m["attributes"]},
                    m["channels"], m["labels"], m["semantics"], m["source"], m["analyser"],
                    m["export"], m.get("live")))
            else:
                out.append(Metadata(m["name"], m["values"], m["analyser"], m["export"]))
        return out
