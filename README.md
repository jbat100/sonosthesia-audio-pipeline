# sonosthesia-audio-pipeline

Music analysis for real-time engines. The pipeline analyses a music file
and writes what it finds to a compact streaming file (`.xas`): signals
and events for driving procedural visuals, lighting or anything else
from the music. A viewer shows such a file against its audio.

The repository holds several tools in several languages, one folder per
toolchain, around one file format.

| Folder | What | Toolchain | State |
| --- | --- | --- | --- |
| [pipeline/](pipeline/README.md) | The analysis, and the reference writer and reader of XAS. Command `sonosthesia-audio` | Python | Version 3 in development on `dev`; 2.2 on PyPI from `release/2.2` |
| [viewer/python/](viewer/python/README.md) | The viewer as first built, with Qt. Command `sonosthesia-audio-view` | Python | Built, 0.1.0. Slow to move on a real track |
| [viewer/web/](viewer/web/README.md) | A viewer in the browser, nothing to install | TypeScript | Built; not yet on a public host |
| [viewer/rust/](viewer/rust/README.md) | A viewer as a native program | Rust | Planned |
| [viewer/spec/](viewer/spec/README.md) | What a viewer does, without reference to a language or a toolkit | None | Version 1 |
| [schemas/](schemas/xas2.md) | The XAS format and the reader operations | None | Version 2; version 1 is the released format |
| [fixtures/](fixtures/README.md) | Test data shared by the implementations, with the script that makes it | Made with Python, read by all | |
| [docs/](docs/) | Signals, corrections, recipes, the viewer as built, the design documents | None | |

## Start here

- **To analyse a track**: [pipeline/README.md](pipeline/README.md).
- **To look at a file**: [viewer/web/README.md](viewer/web/README.md),
  in a browser, or [docs/Viewer.md](docs/Viewer.md), the Qt viewer.
- **To read a file in another language**:
  [schemas/xas2.md](schemas/xas2.md), and the conformance fixture in
  [fixtures/xas2/](fixtures/README.md).
- **To build the Rust viewer**, or to change the web one: the plan in
  its folder ([Rust](viewer/rust/PLAN.md), [web](viewer/web/PLAN.md)),
  which starts from [the specification](viewer/spec/README.md).
- **To change anything**: [AGENTS.md](AGENTS.md) first.

## The Python side

One virtual environment at the root serves both Python packages:

```
python -m venv .venv
.venv/bin/pip install -e "pipeline[all]" -e viewer/python      # .venv\Scripts\pip on Windows
.venv/bin/python -m unittest discover -s pipeline/tests
.venv/bin/python -m unittest discover -s viewer/python/tests
```

Audio files are kept in Git LFS: install it (`git lfs install`) before
cloning, or run `git lfs pull` after.

Licence: MIT ([LICENSE](LICENSE)).
