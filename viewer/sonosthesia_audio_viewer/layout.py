"""Pages as data: which lane draws which stream.

A page is a name and a list of lanes; a lane names the streams it draws by
pattern (`<stem>.band.*`). Resolving a page against a file leaves out the
lanes whose streams are absent, and a page with no lane left is not
listed. The renderer of a stream is chosen from what its descriptor says,
so a file the viewer has never heard of can still be drawn; the pages add
grouping, order and a few overrides.

Nothing here uses Qt.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Optional

from .document import CONTINUOUS, POINT, SEGMENT, Signal, XasData

# renderers of streams
CURVE, STEP, WRAP, POSITION, HEATMAP, TRAJECTORY = (
    "curve", "step", "wrap", "position", "heatmap", "trajectory")
MARKERS, PIANOROLL, BANDS, TEXT, GATES = "markers", "pianoroll", "bands", "text", "gates"
# the two lanes that come from the audio
WAVEFORM, SPECTROGRAM = "waveform", "spectrogram"

VALUE_RENDERERS = (CURVE, STEP, WRAP, POSITION, TRAJECTORY)
ROW_RENDERERS = (MARKERS, BANDS, TEXT, GATES)
HEIGHT_ATTRIBUTES = ("strength", "velocity", "level")

OVERVIEW, ALL, BAKED = "Overview", "All", "Baked"
MIX = "mix"


def renderer_for(signal: Signal) -> str:
    """The rules of section 7 of the plan."""
    if signal.kind == CONTINUOUS:
        if signal.dimension > 3:
            return HEATMAP
        if signal.dimension > 1:
            return TRAJECTORY
        if signal.monotonic:
            return POSITION
        if signal.interpolation == "step":
            return STEP
        if signal.interpolation == "wrap":
            return WRAP
        return CURVE
    entry = signal.entry
    labels = entry.get("labels") or []
    if signal.kind == SEGMENT:
        count = len(signal.track)
        used = len(set(signal.track.label.tolist())) if labels else 0
        # about one label per record, and labels that are text: lyrics
        if used >= 8 and 2 * used >= count and sum(map(len, labels)) >= 4 * len(labels):
            return TEXT
        return BANDS
    if "pitch" in (entry.get("attributes") or []) and not labels:
        return PIANOROLL
    return MARKERS


@dataclass
class Layer:
    renderer: str
    signal: Optional[str] = None            # None for the waveform and the spectrogram
    options: dict = field(default_factory=dict)


@dataclass
class Lane:
    key: str                                # identity within the page, kept over a reload
    title: str
    layers: list
    height: int = 80
    options: dict = field(default_factory=dict)

    @property
    def signals(self) -> list:
        return [layer.signal for layer in self.layers if layer.signal]


@dataclass
class Page:
    name: str
    lanes: list = field(default_factory=list)
    stems: list = field(default_factory=list)       # choices of a per-stem page
    stem: str = ""
    summary: bool = False                           # the overview shows the file summary
    tree: bool = False                              # "All" shows the tree of streams
    notes: bool = False                             # has a piano roll over the spectrogram


@dataclass
class ViewState:
    """What the user chose, kept when the file is reloaded."""
    page: str = OVERVIEW
    stems: dict = field(default_factory=dict)       # page name -> stem
    ticked: list = field(default_factory=list)      # streams ticked on the "All" page
    heights: dict = field(default_factory=dict)     # lane key -> attribute that sets the height
    normalised: bool = False
    grid: bool = False
    notes_over_spectrogram: bool = True


# ------------------------------------------------------------ the page table

def L(pattern: str, renderer: Optional[str] = None, **options):
    """A layer of a lane: a pattern, a renderer to use in place of the
    rule, and options for the drawing."""
    return pattern, renderer, options


@dataclass
class LaneSpec:
    title: str
    layers: list
    height: int = 80
    options: dict = field(default_factory=dict)
    each_stem: bool = False         # a lane per stem of the file
    split: bool = False             # a lane per stream matched


@dataclass
class PageSpec:
    name: str
    lanes: list
    per_stem: bool = False


WAVE = LaneSpec("waveform", [L("@waveform")], 70)
SPEC = LaneSpec("spectrogram", [L("@spectrogram")], 200)

PAGES = [
    PageSpec(OVERVIEW, [
        WAVE,
        LaneSpec("spectrogram", [L("@spectrogram")], 150),
        LaneSpec("loudness", [L("mix.loudness")], 70),
        LaneSpec("structure", [L("structure.sections"), L("structure.roles")]),
        LaneSpec("bars and tempo", [L("bar.bars", label="{number:.0f}"),
                                    L("pulse.tempo", fit=True)]),
        LaneSpec("harmony", [L("harmony.key"), L("harmony.chords")]),
        LaneSpec("layers", [L("*.active", GATES)]),
        LaneSpec("accents", [L("director.accents", filter=("level", 4.0), height="level"),
                             L("director.climaxes"), L("structure.drops")]),
        LaneSpec("lyrics", [L("vocals.lines", TEXT)]),
        LaneSpec("cues", [L("cues")]),
    ]),
    PageSpec("Signal", [
        LaneSpec("loudness and peak", [L("<stem>.loudness"), L("<stem>.peak")], 90),
        LaneSpec("bands", [L("<stem>.band.*")], 110),
        LaneSpec("brightness, spread, rolloff",
                 [L("@spectrogram", mix_only=True), L("<stem>.brightness", on_pitch=True),
                  L("<stem>.spread", on_pitch=True), L("<stem>.rolloff", on_pitch=True)], 220),
        LaneSpec("noisiness", [L("<stem>.noisiness")]),
        LaneSpec("flux", [L("<stem>.flux")]),
        LaneSpec("percussiveness, width, roughness",
                 [L("<stem>.percussiveness"), L("<stem>.width"), L("<stem>.roughness")]),
        LaneSpec("balance", [L("<stem>.balance", line=0.0)]),
        LaneSpec("spectrum", [L("<stem>.spectrum")], 120),
    ], per_stem=True),
    PageSpec("Onsets", [
        WAVE,
        LaneSpec("flux", [L("<stem>.flux")]),
        LaneSpec("onsets", [L("<stem>.onsets")], 160, {"choice": True}),
    ], per_stem=True),
    PageSpec("Time", [
        WAVE,
        LaneSpec("pulses, beats, bars",
                 [L("pulse.pulses", height="weight"), L("beat.beats", height="weight"),
                  L("bar.bars", label="{number:.0f}  {label}")]),
        LaneSpec("phase", [L("bar.position"), L("beat.position"), L("pulse.position")], 90),
        LaneSpec("tempo", [L("pulse.tempo"), L("beat.tempo")]),
        LaneSpec("confidence",
                 [L("pulse.confidence"), L("beat.confidence"), L("bar.confidence")]),
        LaneSpec("tempo regions", [L("tempo.regions", label="{tempo:.2f} /min")]),
        LaneSpec("feel", [L("beat.feel")]),
    ]),
    PageSpec("Layers", [
        LaneSpec("<stem>", [L("<stem>.loudness", fit=True), L("<stem>.active", STEP, fit=True)],
                 60, each_stem=True),
        LaneSpec("count", [L("layers.count")], 60),
        LaneSpec("changes", [L("layers.changes")]),
    ]),
    PageSpec("Drums", [
        WAVE,
        LaneSpec("hits", [L("drums.hits")], 150),
        LaneSpec("kick and snare rate", [L("drums.kick.rate"), L("drums.snare.rate")]),
        LaneSpec("blast", [L("drums.blast")]),
        LaneSpec("patterns", [L("drums.patterns")]),
        LaneSpec("fills", [L("drums.fills")]),
        LaneSpec("density and syncopation", [L("drums.density"), L("drums.syncopation")]),
    ]),
    PageSpec("Pitch", [
        LaneSpec("notes", [L("@spectrogram", toggle=True), L("<stem>.notes", PIANOROLL),
                           L("<stem>.pitch", on_pitch=True, voiced="<stem>.voicing")], 360),
        LaneSpec("voicing", [L("<stem>.voicing")], 60),
    ], per_stem=True),
    PageSpec("Structure", [
        LaneSpec("sections", [L("structure.sections")]),
        LaneSpec("roles", [L("structure.roles")]),
        LaneSpec("phrases", [L("structure.phrases", label="{index:.0f}")]),
        LaneSpec("novelty", [L("structure.novelty", line=0.5)]),
        LaneSpec("builds and drops", [L("structure.builds"), L("structure.drops")]),
        LaneSpec("phase", [L("section.position"), L("phrase.position")], 90),
    ]),
    PageSpec("Harmony", [
        LaneSpec("spectrogram, 55 Hz to 2 kHz", [L("@spectrogram")], 200,
                 {"pitch_range": (33.0, 95.0)}),
        LaneSpec("chroma", [L("harmony.chroma")], 110),
        LaneSpec("key", [L("harmony.key")]),
        LaneSpec("chords", [L("harmony.chords")]),
        LaneSpec("fifths", [L("harmony.fifths")], 90),
        LaneSpec("clarity", [L("harmony.clarity")], 60),
        LaneSpec("majorness", [L("harmony.majorness", line=0.0)], 60),
        LaneSpec("tension", [L("harmony.tension")], 60),
        LaneSpec("rate", [L("harmony.rate")], 60),
    ]),
    PageSpec("Direction", [
        LaneSpec("accents", [L("director.accents", rows="level", height="strength")], 170),
        LaneSpec("climaxes", [L("director.climaxes")]),
        LaneSpec("tension", [L("director.tension")]),
    ]),
    PageSpec("Mood", [
        LaneSpec("arousal and valence", [L("mood.arousal"), L("mood.valence")], 100),
        LaneSpec("axis", [L("mood.axis.*", line=0.0)], split=True),
        LaneSpec("timbre", [L("timbre.position")], 110),
        LaneSpec("semantic", [L("semantic.position")], 110),
    ]),
    PageSpec("Lyrics", [
        LaneSpec("lines", [L("vocals.lines", TEXT)]),
        LaneSpec("words", [L("vocals.words", TEXT)]),
        LaneSpec("score notes", [L("score.notes", PIANOROLL)], 260),
        LaneSpec("score hits", [L("score.hits")], 130),
        LaneSpec("score markers", [L("score.markers")]),
        LaneSpec("score lyrics", [L("score.lyrics")]),
        LaneSpec("alignment", [L("alignment.confidence")], 70, {"spans": ("alignment", "unaligned")}),
    ]),
]

PAGE_NAMES = [p.name for p in PAGES] + [BAKED, ALL]


# ----------------------------------------------------------------- resolving

def _match(pattern: str, stem: str, names: list) -> list:
    wanted = pattern.replace("<stem>", stem)
    if any(ch in wanted for ch in "*?["):
        return [n for n in names if fnmatchcase(n, wanted)]
    return [wanted] if wanted in names else []


def _row_height(xas: XasData, layers: list) -> int:
    """Height of a lane of rows: room for each row, more for stems."""
    rows = 0
    for layer in layers:
        signal = xas.get(layer.signal) if layer.signal else None
        if signal is None or layer.renderer not in ROW_RENDERERS:
            continue
        if layer.renderer == MARKERS:
            rows += 2 * len(marker_rows(signal, layer.options))
        else:
            rows += max(1, len(signal.entry.get("channels") or []))
    return 0 if rows == 0 else 14 + 22 * rows


def marker_rows(signal: Signal, options: dict) -> list:
    """How the events of a stream are spread over rows: [(name, kind,
    index)] with kind `label`, `channel`, `attribute` or `all`."""
    entry = signal.entry
    by = options.get("rows")
    if by and by in signal.track.attributes:
        values = sorted({int(round(float(v))) for v in signal.track.attributes[by]}, reverse=True)
        return [(f"{by} {v}", "attribute", v) for v in values] or [(signal.name, "all", 0)]
    labels, channels = entry.get("labels") or [], entry.get("channels") or []
    if 1 < len(labels) <= 16:
        return [(name, "label", i) for i, name in enumerate(labels)]
    if len(channels) > 1:
        return [(name, "channel", i) for i, name in enumerate(channels)]
    return [(signal.name, "all", 0)]


def _resolve_lane(spec: LaneSpec, xas: XasData, names: list, stem: str, key: str,
                  state: ViewState) -> Optional[Lane]:
    layers = []
    for pattern, renderer, options in spec.layers:
        if options.get("mix_only") and stem != MIX:
            continue
        if pattern in ("@waveform", "@spectrogram"):
            layers.append(Layer(pattern[1:], None, dict(options)))
            continue
        for name in _match(pattern, stem, names):
            opts = dict(options)
            if "voiced" in opts:
                opts["voiced"] = opts["voiced"].replace("<stem>", stem)
            layers.append(Layer(renderer or renderer_for(xas.get(name)), name, opts))
    if not any(layer.signal for layer in layers):
        audio_only = all(p in ("@waveform", "@spectrogram") for p, _, _ in spec.layers)
        if not audio_only:
            return None
    if spec.options.get("choice"):
        chosen = state.heights.get(key)
        for layer in layers:
            if layer.renderer == MARKERS and chosen:
                layer.options["height"] = chosen
    height = max(spec.height, _row_height(xas, layers)) if xas is not None else spec.height
    return Lane(key, spec.title.replace("<stem>", stem), layers, height, dict(spec.options))


def _resolve_page(spec: PageSpec, xas: XasData, names: list, stem: str,
                  state: ViewState) -> list:
    lanes = []
    for i, lane_spec in enumerate(spec.lanes):
        if lane_spec.each_stem:
            for each in xas.stems:
                lane = _resolve_lane(lane_spec, xas, names, each, f"{spec.name}/{i}/{each}", state)
                if lane is not None:
                    lanes.append(lane)
        elif lane_spec.split:
            pattern, renderer, options = lane_spec.layers[0]
            for name in _match(pattern, stem, names):
                one = LaneSpec(name, [(name, renderer, options)], lane_spec.height,
                               lane_spec.options)
                lanes.append(_resolve_lane(one, xas, names, stem, f"{spec.name}/{i}/{name}", state))
        else:
            lane = _resolve_lane(lane_spec, xas, names, stem, f"{spec.name}/{i}", state)
            if lane is not None:
                lanes.append(lane)
    return lanes


def _has_streams(lanes: list) -> bool:
    return any(lane.signals for lane in lanes)


def recipe_source(recipe) -> Optional[str]:
    """The stream a recipe is made from: its `source`, or the first one
    found inside an inline recipe."""
    if isinstance(recipe, str):
        return recipe
    if isinstance(recipe, dict):
        for key in ("source", "a", "b"):
            found = recipe_source(recipe.get(key))
            if found:
                return found
    return None


def _baked_page(xas: XasData) -> Page:
    page = Page(BAKED)
    for signal in xas.signals.values():
        if not signal.baked or signal.kind != CONTINUOUS:
            continue
        layers = []
        source = xas.get(recipe_source(signal.entry.get("recipe")) or "")
        if source is not None and source.name != signal.name:
            renderer = renderer_for(source)
            if renderer not in (HEATMAP, PIANOROLL):
                layers.append(Layer(renderer, source.name, {"fit": True, "dim": True}))
        layers.append(Layer(renderer_for(signal), signal.name, {"fit": True, "strong": True}))
        page.lanes.append(Lane(f"{BAKED}/{signal.name}", signal.name, layers,
                               max(70, _row_height(xas, layers))))
    return page


def lane_for(xas: XasData, name: str) -> Lane:
    """A lane of its own for one stream, with the renderer of the rule: a
    line of the "All" page."""
    signal = xas.get(name)
    renderer = renderer_for(signal)
    layers = [Layer(renderer, name, {})]
    height = {HEATMAP: 110, PIANOROLL: 240, TRAJECTORY: 100}.get(renderer, 70)
    return Lane(f"{ALL}/{name}", name, layers, max(height, _row_height(xas, layers)))


def _all_page(xas: XasData, state: ViewState) -> Page:
    page = Page(ALL, tree=True)
    state.ticked = [name for name in state.ticked if name in xas.signals]
    page.lanes = [lane_for(xas, name) for name in state.ticked]
    return page


def build_pages(xas: Optional[XasData], state: ViewState) -> list:
    """The pages to list for a file, in order. `state` supplies the stem
    chosen on each per-stem page and the ticks of the "All" page, and is
    corrected where the file no longer has what was chosen."""
    if xas is None:
        only = Page(OVERVIEW, summary=True)
        only.lanes = [Lane(f"{OVERVIEW}/0", "waveform", [Layer(WAVEFORM)], 90),
                      Lane(f"{OVERVIEW}/1", "spectrogram", [Layer(SPECTROGRAM)], 260)]
        return [only]
    names = list(xas.signals)
    pages = []
    for spec in PAGES:
        page = Page(spec.name, summary=spec.name == OVERVIEW)
        if spec.per_stem:
            page.stems = [stem for stem in [MIX] + xas.stems
                          if _has_streams(_resolve_page(spec, xas, names, stem, state))]
            if not page.stems:
                continue
            chosen = state.stems.get(spec.name)
            page.stem = chosen if chosen in page.stems else page.stems[0]
            state.stems[spec.name] = page.stem
        page.lanes = _resolve_page(spec, xas, names, page.stem or MIX, state)
        page.notes = any(layer.options.get("toggle") for lane in page.lanes for layer in lane.layers)
        if _has_streams(page.lanes) or spec.name == OVERVIEW:
            pages.append(page)
    baked = _baked_page(xas)
    if baked.lanes:
        pages.append(baked)
    pages.append(_all_page(xas, state))
    return pages


def reachable(pages: list) -> set:
    """Names of the streams drawn by some lane of the pages."""
    return {name for page in pages for lane in page.lanes for name in lane.signals}


def tree(xas: XasData) -> list:
    """The tree of the "All" page: [(stream name, [signal names])], with
    an event stream as its own only child."""
    groups = {}
    for signal in xas.signals.values():
        groups.setdefault(signal.stream, []).append(signal.name)
    return list(groups.items())
