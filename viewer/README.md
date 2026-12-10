# The XAS viewer

A viewer loads a music file with its `.xas` file, draws the analysis
against the audio on one time axis, and plays the audio with a playhead
over everything drawn. It is the way to check by eye and by ear that a
bar line, a chord or a kick sits where the music puts it.

| Folder | What | State |
| --- | --- | --- |
| [spec/](spec/) | The specification: what a viewer does, without reference to a language or a toolkit | Version 1, 2026-12-10 |
| [python/](python/) | The Qt viewer (PySide6, pyqtgraph), package `sonosthesia_audio_viewer` | Built, 0.1.0. It needs the pipeline's Python package and is slow to move |
| [web/](web/) | A viewer for the browser (TypeScript, WebGL2) | Built: [web/README.md](web/README.md), and [web/PLAN.md](web/PLAN.md) for what was measured. Not yet on a public host |
| [rust/](rust/) | A native viewer (Rust, egui and wgpu) | Planned: [rust/PLAN.md](rust/PLAN.md) |

The web and Rust viewers are written from the specification and tested
against the shared [fixtures](../fixtures/). Neither needs Python, at
run time or to be built and tested.

Each folder has its own toolchain, its own ignore file and its own
tests. Nothing in one depends on another, with one exception: the
fixtures and `spec/pages.json` are generated from `python/` for as long
as the Qt viewer is kept.

Start with [spec/README.md](spec/README.md). The Qt viewer as built is
described for its users in [docs/Viewer.md](../docs/Viewer.md), and the
plan it was built from, with what was measured, is
[docs/Phase2.md](../docs/Phase2.md).
