"""XAS version 2 container: writer and low-level reader.

The container (64-byte header, 8-byte aligned chunks with CRC-32C, tail
index, tick time) is unchanged from version 1. Streams are defined by the
JSON descriptor. See schemas/xas2.md.
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import numpy as np

from .tracks import Component, ContinuousTrack, EventTrack, SEGMENT, POINT

HEADER = struct.Struct("<4sHHHHIQIIQIIQII")
CHUNK_HEADER = struct.Struct("<4sBBHIHHIIIQQI")
INDEX_HEADER = struct.Struct("<4sHHHHIQII")
INDEX_ENTRY = struct.Struct("<BBHIQIIQQII")

MAGIC = b"XAS2"
CHUNK_MAGIC = b"XASK"
INDEX_MAGIC = b"XASI"
MAJOR, MINOR = 2, 0
KIND_CONTINUOUS, KIND_EVENT = 1, 2
CODEC_FRAME, CODEC_RECORD = 1, 2
ENCODING = {KIND_CONTINUOUS: "frame-v2", KIND_EVENT: "record-v2"}
HEADER_SIZE, CHUNK_HEADER_SIZE, INDEX_HEADER_SIZE, INDEX_ENTRY_SIZE = 64, 48, 32, 48
FLAG_HAS_INDEX, FLAG_FINALIZED = 1, 2
DEFAULT_CHUNK_PAYLOAD = 32 * 1024
FORMAT_NAME = "sonosthesia-streaming-audio-analysis"

NP_CODEC = {"float32": "<f4", "uint16": "<u2", "uint8": "u1"}
CODEC_MAX = {"uint16": 65535.0, "uint8": 255.0}
RECORD_PREFIX = [("start", "<u4"), ("duration", "<u4"), ("channel", "<u2"), ("label", "<u2")]


def _crc_table():
    table = []
    for value in range(256):
        crc = value
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
        table.append(crc)
    return tuple(table)


_CRC = _crc_table()


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    table = _CRC
    for byte in data:
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _align8(n: int) -> int:
    return (n + 7) & ~7


def _frame_dtype(components) -> np.dtype:
    fields = []
    for i, c in enumerate(components):
        base = NP_CODEC[c["codec"]]
        dim = int(c.get("dimension", 1))
        fields.append((f"c{i}", base, (dim,)))
    return np.dtype(fields)


def _record_dtype(attribute_count: int) -> np.dtype:
    fields = list(RECORD_PREFIX)
    if attribute_count:
        fields.append(("attributes", "<f4", (attribute_count,)))
    return np.dtype(fields)


def _encode_continuous(track: ContinuousTrack, stream_id: int, sample_rate: int):
    period_ticks = int(round(track.period * sample_rate))
    if period_ticks <= 0:
        raise ValueError(f"{track.name}: period is below one tick")
    comps, col = [], 0
    for c in track.components:
        d = c.describe()
        data = track.values[:, col:col + c.dimension]
        if c.codec in CODEC_MAX:
            finite = data[np.isfinite(data)]
            lo = float(finite.min()) if finite.size else 0.0
            hi = float(finite.max()) if finite.size else 1.0
            if hi <= lo:
                hi = lo + 1.0
            d["quant"] = [lo, hi]
        comps.append(d)
        col += c.dimension
    dtype = _frame_dtype(comps)
    frames = np.zeros(track.frames, dtype=dtype)
    col = 0
    for i, c in enumerate(track.components):
        data = np.nan_to_num(track.values[:, col:col + c.dimension], nan=0.0,
                             posinf=np.finfo(np.float32).max, neginf=np.finfo(np.float32).min)
        if c.codec in CODEC_MAX:
            lo, hi = comps[i]["quant"]
            q = np.rint((data - lo) / (hi - lo) * CODEC_MAX[c.codec])
            data = np.clip(q, 0, CODEC_MAX[c.codec])
        frames[f"c{i}"] = data
        col += c.dimension
    descriptor = {
        "id": stream_id, "kind": "continuous", "name": track.name,
        "encoding": ENCODING[KIND_CONTINUOUS],
        "firstTick": int(round(track.start * sample_rate)), "periodTicks": period_ticks,
        "frameSize": dtype.itemsize, "source": track.source, "analyser": track.analyser,
        "components": comps,
    }
    return descriptor, frames


def _encode_events(track: EventTrack, stream_id: int, sample_rate: int):
    names = list(track.attributes)
    dtype = _record_dtype(len(names))
    records = np.zeros(len(track), dtype=dtype)
    start = np.rint(track.start * sample_rate).astype(np.int64)
    start = np.maximum(start, 0)
    records["duration"] = np.rint(np.maximum(track.duration, 0) * sample_rate).astype(np.int64)
    records["channel"] = track.channel
    records["label"] = track.label
    if names:
        records["attributes"] = np.nan_to_num(np.stack([track.attributes[k] for k in names], axis=1))
    descriptor = {
        "id": stream_id, "kind": "event", "name": track.name,
        "encoding": ENCODING[KIND_EVENT], "semantics": track.semantics,
        "recordSize": dtype.itemsize, "channels": list(track.channels),
        "labels": list(track.labels), "attributes": names,
        "source": track.source, "analyser": track.analyser, "count": len(track),
    }
    if track.live:
        descriptor["live"] = track.live
    return descriptor, records, start


def write_xas(path, sample_rate: int, duration: float, tracks: list, descriptor: dict,
              chunk_payload: int = DEFAULT_CHUNK_PAYLOAD) -> dict:
    """Write tracks to an XAS v2 file. `descriptor` holds the top-level
    fields other than format, version, sampleRate, duration and streams."""
    sample_rate = int(sample_rate)
    streams, chunks = [], []      # chunks: (first, stream_id, kind, codec, payload, count, last)
    for stream_id, track in enumerate(tracks):
        if isinstance(track, ContinuousTrack):
            desc, frames = _encode_continuous(track, stream_id, sample_rate)
            per = max(1, chunk_payload // frames.dtype.itemsize)
            first0, period = desc["firstTick"], desc["periodTicks"]
            for i in range(0, len(frames), per):
                part = frames[i:i + per]
                first = first0 + i * period
                chunks.append((first, stream_id, KIND_CONTINUOUS, CODEC_FRAME, part.tobytes(),
                               len(part), first + (len(part) - 1) * period))
        elif isinstance(track, EventTrack):
            desc, records, start = _encode_events(track, stream_id, sample_rate)
            per = max(1, chunk_payload // records.dtype.itemsize)
            for i in range(0, len(records), per):
                part = records[i:i + per].copy()
                first = int(start[i])
                part["start"] = start[i:i + per] - first
                last = int((start[i:i + per] + part["duration"]).max())
                chunks.append((first, stream_id, KIND_EVENT, CODEC_RECORD, part.tobytes(),
                               len(part), last))
        else:
            raise TypeError(f"cannot write {type(track)}")
        streams.append(desc)

    full = {"format": FORMAT_NAME, "version": MAJOR, "sampleRate": sample_rate,
            "duration": float(duration)}
    full.update(descriptor)
    full["streams"] = streams
    blob = json.dumps(full, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(blob) > 1024 * 1024:
        raise ValueError("XAS descriptor exceeds the 1 MiB limit")

    chunks.sort(key=lambda c: (c[0], c[1]))
    entries = []
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w+b") as f:
        f.write(b"\0" * HEADER_SIZE)
        f.write(blob)
        f.write(b"\0" * (_align8(f.tell()) - f.tell()))
        for first, stream_id, kind, codec, payload, count, last in chunks:
            offset = f.tell()
            f.write(CHUNK_HEADER.pack(CHUNK_MAGIC, kind, codec, 0, stream_id, CHUNK_HEADER_SIZE,
                                      0, len(payload), count, 0, first, last, crc32c(payload)))
            f.write(payload)
            f.write(b"\0" * ((-len(payload)) & 7))
            entries.append(INDEX_ENTRY.pack(kind, codec, 0, stream_id, offset, f.tell() - offset,
                                            count, first, last, len(payload), 0))
        index_offset = f.tell()
        index_payload = b"".join(entries)
        f.write(INDEX_HEADER.pack(INDEX_MAGIC, MAJOR, INDEX_HEADER_SIZE, INDEX_ENTRY_SIZE, 0,
                                  len(entries), index_offset + INDEX_HEADER_SIZE,
                                  crc32c(index_payload), 0))
        f.write(index_payload)
        file_size = f.tell()
        prefix = HEADER.pack(MAGIC, MAJOR, MINOR, HEADER_SIZE, FLAG_HAS_INDEX | FLAG_FINALIZED,
                             sample_rate, int(round(duration * sample_rate)), HEADER_SIZE,
                             len(blob), index_offset, len(entries), 0, file_size, crc32c(blob), 0)
        f.seek(0)
        f.write(prefix[:-4] + struct.pack("<I", crc32c(prefix[:HEADER_SIZE - 4])))
        f.flush()
        os.fsync(f.fileno())
    return {"path": str(path), "bytes": file_size, "chunks": len(entries), "streams": len(streams)}


class XasContainer:
    """Parses header, descriptor and index; decodes whole streams on demand."""

    def __init__(self, path, verify_crc: bool = True):
        self.path = Path(path)
        self.verify_crc = verify_crc
        with open(self.path, "rb") as f:
            raw = f.read(HEADER_SIZE)
            if len(raw) != HEADER_SIZE:
                raise ValueError("truncated XAS header")
            (magic, major, minor, header_size, flags, tps, duration_ticks, d_off, d_size,
             index_offset, chunk_count, _r, file_size, d_crc, h_crc) = HEADER.unpack(raw)
            if magic != MAGIC or major != MAJOR:
                raise ValueError(f"not an XAS v2 file (magic {magic!r}, version {major})")
            if header_size != HEADER_SIZE or flags & ~(FLAG_HAS_INDEX | FLAG_FINALIZED):
                raise ValueError("unsupported XAS header")
            if verify_crc and crc32c(raw[:HEADER_SIZE - 4]) != h_crc:
                raise ValueError("XAS header CRC mismatch")
            physical = os.path.getsize(self.path)
            if not flags & FLAG_FINALIZED or not flags & FLAG_HAS_INDEX:
                raise ValueError("XAS file is not finalized")
            if file_size != physical or d_off + d_size > physical or index_offset >= physical:
                raise ValueError("XAS header offsets are outside the file")
            f.seek(d_off)
            blob = f.read(d_size)
            if verify_crc and crc32c(blob) != d_crc:
                raise ValueError("XAS descriptor CRC mismatch")
            self.descriptor = json.loads(blob.decode("utf-8"))
            f.seek(index_offset)
            ih = f.read(INDEX_HEADER_SIZE)
            imagic, imajor, ihs, ies, _f, count, first_entry, icrc, _r2 = INDEX_HEADER.unpack(ih)
            if imagic != INDEX_MAGIC or ies != INDEX_ENTRY_SIZE or count != chunk_count:
                raise ValueError("invalid XAS index")
            payload = f.read(count * INDEX_ENTRY_SIZE)
            if verify_crc and crc32c(payload) != icrc:
                raise ValueError("XAS index CRC mismatch")
        self.major, self.minor = major, minor
        self.chunk_count = chunk_count
        self.sample_rate = tps
        self.duration = duration_ticks / tps
        self.streams = {s["id"]: s for s in self.descriptor["streams"]}
        self.index = {sid: [] for sid in self.streams}
        for i in range(count):
            kind, codec, _fl, sid, offset, stored, records, first, last, psize, _r3 = \
                INDEX_ENTRY.unpack_from(payload, i * INDEX_ENTRY_SIZE)
            if sid not in self.streams:
                raise ValueError(f"index entry for unknown stream {sid}")
            self.index[sid].append((first, last, offset, psize, records, kind, codec))
        for entries in self.index.values():
            entries.sort()
        self._cache = {}

    def _read_chunk(self, f, sid, entry):
        first, last, offset, psize, records, kind, codec = entry
        f.seek(offset)
        head = f.read(CHUNK_HEADER_SIZE)
        (magic, ckind, ccodec, _fl, csid, hsize, _r0, cpsize, crecords, _r1, cfirst, clast,
         ccrc) = CHUNK_HEADER.unpack(head)
        if (magic != CHUNK_MAGIC or csid != sid or cpsize != psize or crecords != records
                or cfirst != first or clast != last or ckind != kind or ccodec != codec):
            raise ValueError(f"chunk header disagrees with index (stream {sid})")
        payload = f.read(psize)
        if self.verify_crc and crc32c(payload) != ccrc:
            raise ValueError(f"chunk CRC mismatch (stream {sid})")
        return payload

    def read_stream(self, sid: int):
        """Decode a whole stream to a ContinuousTrack or EventTrack."""
        if sid in self._cache:
            return self._cache[sid]
        s = self.streams[sid]
        sr = self.sample_rate
        with open(self.path, "rb") as f:
            payloads = [(e, self._read_chunk(f, sid, e)) for e in self.index[sid]]
        if s["kind"] == "continuous":
            dtype = _frame_dtype(s["components"])
            if dtype.itemsize != s["frameSize"]:
                raise ValueError(f"{s['name']}: frame size mismatch")
            frames = np.concatenate([np.frombuffer(p, dtype=dtype) for _, p in payloads]) \
                if payloads else np.zeros(0, dtype=dtype)
            cols, comps = [], []
            for i, c in enumerate(s["components"]):
                data = frames[f"c{i}"].astype(np.float32)
                if c["codec"] in CODEC_MAX:
                    lo, hi = c["quant"]
                    data = lo + data / CODEC_MAX[c["codec"]] * (hi - lo)
                cols.append(data)
                comps.append(Component(
                    c["name"], c.get("unit", ""), c["codec"], c.get("interpolation", "linear"),
                    c.get("range"), c.get("period"), c.get("dimension", 1),
                    c.get("monotonic", False), c.get("window"), c.get("alignment"),
                    c.get("baked", False), c.get("recipe"), c.get("live")))
            values = np.concatenate(cols, axis=1) if cols else np.zeros((0, 0), np.float32)
            track = ContinuousTrack(s["name"], s["periodTicks"] / sr, comps, values,
                                    s["firstTick"] / sr, s.get("source", ""), s.get("analyser", ""))
        else:
            names = s["attributes"]
            dtype = _record_dtype(len(names))
            if dtype.itemsize != s["recordSize"]:
                raise ValueError(f"{s['name']}: record size mismatch")
            starts, parts = [], []
            for entry, p in payloads:
                rec = np.frombuffer(p, dtype=dtype)
                parts.append(rec)
                starts.append(entry[0] + rec["start"].astype(np.int64))
            rec = np.concatenate(parts) if parts else np.zeros(0, dtype=dtype)
            start = np.concatenate(starts) if starts else np.zeros(0, np.int64)
            attrs = {k: rec["attributes"][:, i] for i, k in enumerate(names)} if names else {}
            track = EventTrack(s["name"], start / sr, rec["duration"] / sr, rec["channel"],
                               rec["label"], attrs, s.get("channels", []), s.get("labels", []),
                               s.get("semantics", POINT), s.get("source", ""),
                               s.get("analyser", ""), True, s.get("live"))
        self._cache[sid] = track
        return track

    def tracks(self) -> list:
        return [self.read_stream(sid) for sid in sorted(self.streams)]


__all__ = ["write_xas", "XasContainer", "crc32c", "SEGMENT", "POINT"]
