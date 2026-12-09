"""Reference reader for XAS v2.

Basic level: sample a component, events in a range, segment at a time.
Full level: proximity queries and windowed sampling (schemas/xas2.md,
section 6). This reader decodes whole streams for simplicity; an engine
reader should keep a bounded chunk cache instead.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from . import ops
from .recipes import parse_duration
from .tracks import ContinuousTrack, EventTrack, SEGMENT
from .xas import XasContainer

LEVELS = ("pulse", "beat", "bar", "phrase", "section")


class XasFile:
    def __init__(self, path, verify_crc: bool = True):
        self.container = XasContainer(path, verify_crc)
        self.descriptor = self.container.descriptor
        self.duration = self.container.duration
        self.sample_rate = self.container.sample_rate
        self.continuous_names, self.event_names = {}, {}
        for sid, s in self.container.streams.items():
            if s["kind"] == "continuous":
                for c in s["components"]:
                    self.continuous_names[c["name"]] = sid
            else:
                self.event_names[s["name"]] = sid

    # ---- introspection
    def signals(self) -> list:
        out = []
        for s in self.descriptor["streams"]:
            if s["kind"] == "continuous":
                for c in s["components"]:
                    out.append({"name": c["name"], "kind": "continuous", "stream": s["name"],
                                **{k: v for k, v in c.items() if k != "name"}})
            else:
                out.append({"name": s["name"], "kind": s.get("semantics", "point"),
                            "count": s.get("count"), "channels": s.get("channels", []),
                            "labels": s.get("labels", []), "attributes": s.get("attributes", [])})
        return out

    def track(self, name: str):
        if name in self.event_names:
            return self.container.read_stream(self.event_names[name])
        return self.container.read_stream(self.continuous_names[name])

    def _component(self, name: str):
        track: ContinuousTrack = self.track(name)
        return track, track.component(name), track.get(name)

    def events(self, name: str, channel: Optional[str] = None,
               label: Optional[str] = None) -> EventTrack:
        track: EventTrack = self.track(name)
        if channel is not None:
            track = track.select(track.channel == track.channels.index(channel))
        if label is not None:
            track = track.select(track.label == track.labels.index(label))
        return track

    # ---- basic level
    def sample(self, name: str, t):
        """Interpolated value of a continuous component at time(s) t."""
        track, comp, values = self._component(name)
        return ops.sample(values, track.start, track.period, t, comp.interpolation, comp.period)

    def normalised(self, name: str, t):
        """sample() mapped to 0..1 through the component's range."""
        track, comp, _ = self._component(name)
        lo, hi = comp.range or [0.0, 1.0]
        return np.clip((self.sample(name, t) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)

    def events_in(self, name: str, t0: float, t1: float, channel: Optional[str] = None) -> list:
        """Events overlapping [t0, t1]: start <= t1 and start + duration >= t0."""
        track = self.events(name, channel)
        mask = (track.start <= t1) & (track.end >= t0)
        return [self._record(track, i) for i in np.nonzero(mask)[0]]

    def segment_at(self, name: str, t: float, channel: Optional[str] = None) -> Optional[dict]:
        """The segment active at t, with its progress and neighbours."""
        track = self.events(name, channel)
        k = int(ops.segment_index(track.start, track.end, np.array([t]))[0])
        if k < 0:
            return None
        rec = self._record(track, k)
        rec["progress"] = float(ops.progress(track.start, track.end, np.array([t]))[0])
        rec["since_start"] = float(t - track.start[k])
        rec["until_end"] = float(track.end[k] - t)
        rec["next"] = self._record(track, k + 1) if k + 1 < len(track) else None
        return rec

    @staticmethod
    def _record(track: EventTrack, i: int) -> dict:
        rec = {"index": int(i), "start": float(track.start[i]),
               "duration": float(track.duration[i]),
               "channel": track.channels[track.channel[i]] if track.channels else int(track.channel[i]),
               "label": track.labels[track.label[i]] if track.labels else int(track.label[i])}
        for k, v in track.attributes.items():
            rec[k] = float(v[i])
        return rec

    # ---- full level
    def _position(self, unit: str, t):
        return self.sample(f"{unit}.position", t)

    def _in_unit(self, unit: str, t, other, absent_mask, absent_value):
        if unit == "seconds":
            return np.where(absent_mask, absent_value, np.abs(other - t))
        if unit not in LEVELS:
            raise ValueError(f"unknown unit {unit!r}")
        d = np.abs(self._position(unit, other) - self._position(unit, t))
        total = float(self._position(unit, self.duration) - self._position(unit, 0.0))
        return np.where(absent_mask, total, d)

    def since_previous(self, name: str, t, unit: str = "seconds", channel=None, label=None):
        """Time since the latest record starting at or before t."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        starts = self.events(name, channel, label).start
        d = ops.since_previous(starts, t, np.inf)
        absent = ~np.isfinite(d)
        return self._in_unit(unit, t, t - np.where(absent, 0.0, d), absent, self.duration)

    def until_next(self, name: str, t, unit: str = "seconds", channel=None, label=None):
        """Time until the first record starting after t."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        starts = self.events(name, channel, label).start
        d = ops.until_next(starts, t, np.inf)
        absent = ~np.isfinite(d)
        return self._in_unit(unit, t, t + np.where(absent, 0.0, d), absent, self.duration)

    def progress(self, name: str, t, channel=None):
        track = self.events(name, channel)
        return ops.progress(track.start, track.end, np.atleast_1d(np.asarray(t, dtype=np.float64)))

    def window(self, name: str, t, width, alignment: str = "trailing", shape: str = "box",
               statistic: str = "mean", offset: float = 0.0):
        """Windowed statistic of a continuous component at time(s) t: the
        windowed series is defined at each frame and interpolated linearly
        between frames."""
        track, comp, values = self._component(name)
        amount, unit = parse_duration(width)
        if unit != "seconds":
            ptrack, _, position = self._component(f"{unit}.position")
            direction = {"trailing": "back", "centred": "centre", "leading": "forward"}[alignment]
            amount = ops.span_seconds(position, ptrack.start, ptrack.period, track.times, amount,
                                      direction)
        series = ops.window_series(values, track.period, amount, alignment, shape, statistic, offset)
        return ops.sample(series, track.start, track.period, t)

    # ---- full level: responses over events (sections 6.6 to 6.8)
    def _seconds(self, spec, at, direction: str):
        """Length in seconds of a duration at each of the times `at`."""
        amount, unit = parse_duration(spec)
        at = np.asarray(at, dtype=np.float64)
        if unit == "seconds":
            return np.full(at.shape, amount)
        ptrack, _, position = self._component(f"{unit}.position")
        return ops.span_seconds(position, ptrack.start, ptrack.period, at, amount, direction)

    def _filtered(self, name: str, channel=None, label=None, minimum: Optional[dict] = None) -> EventTrack:
        """Records of a stream, kept by channel, label and the least value of
        attributes (`minimum` maps an attribute name to that value)."""
        track = self.events(name, channel, label)
        for attribute, least in (minimum or {}).items():
            track = track.select(track.attributes[attribute] >= float(least))
        return track

    @staticmethod
    def _unsorted(t, series):
        """Evaluate `series(sorted times)` for times in any order."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        order = np.argsort(t, kind="stable")
        out = np.zeros(len(t))
        out[order] = series(t[order])
        return out

    def envelope(self, name: str, t, attack=0.0, hold=0.0, decay="200 ms", lead=0.0,
                 attack_curve: str = "linear", decay_curve: str = "linear", scale_by=None,
                 scale_range=(0.0, 1.0), combine: str = "maximum", channel=None, label=None,
                 minimum: Optional[dict] = None):
        """One attack, hold and decay per record, evaluated at time(s) t.
        Durations are seconds or texts such as "1/2 beat"; musical durations
        are measured at each record. `lead` may be "attack"."""
        track = self._filtered(name, channel, label, minimum)
        at = track.start
        a = self._seconds(attack, at, "back")
        h = self._seconds(hold, at, "forward")
        d = self._seconds(decay, at, "forward")
        l = a if isinstance(lead, str) and lead == "attack" else self._seconds(lead, at, "back")
        if scale_by:
            lo, hi = scale_range
            strengths = np.clip((track.attributes[scale_by].astype(np.float64) - lo)
                                / max(hi - lo, 1e-12), 0.0, 1.0)
        else:
            strengths = np.ones(len(track))
        return self._unsorted(t, lambda times: ops.envelope_series(
            times, at, strengths, a, h, d, l, attack_curve, decay_curve, combine))

    def approach(self, name: str, t, length="1 bar", curve: str = "linear", release=0.0,
                 release_curve: Optional[str] = None, channel=None, label=None,
                 minimum: Optional[dict] = None):
        """A ramp from 0 to 1 over `length` before each record, then an
        optional `release` back to 0."""
        track = self._filtered(name, channel, label, minimum)
        at = track.start
        rise = self._seconds(length, at, "back")
        fall = self._seconds(release, at, "forward")
        return self._unsorted(t, lambda times: ops.envelope_series(
            times, at, np.ones(len(at)), rise, 0.0, fall, rise, curve, release_curve or curve,
            "maximum"))

    def rate(self, name: str, t, width="1 s", alignment: str = "trailing", channel=None,
             label=None, minimum: Optional[dict] = None):
        """Records per second in a window around time(s) t."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        track = self._filtered(name, channel, label, minimum)
        direction = {"trailing": "back", "centred": "centre", "leading": "forward"}[alignment]
        return ops.rate_series(t, track.start, self._seconds(width, t, direction), alignment)

    def span(self, unit: str, t, amount: float, direction: str = "back"):
        """Seconds taken by `amount` pulses, beats, bars, phrases or sections
        before, after or around time(s) t (section 6.9)."""
        if unit not in LEVELS:
            raise ValueError(f"unknown unit {unit!r}")
        return self._seconds(f"{amount} {unit}", np.atleast_1d(np.asarray(t, dtype=np.float64)),
                             direction)


__all__ = ["XasFile", "SEGMENT"]
