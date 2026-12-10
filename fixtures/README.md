# Fixtures

Test data shared by every implementation in this repository, whatever
its language. A test in TypeScript, Rust or C# reads these files; it
never runs Python.

They are made from the Python reference (the pipeline and the Qt
viewer) by one script:

```
.venv/Scripts/python fixtures/generate.py            # everything
.venv/Scripts/python fixtures/generate.py viewer     # one group
```

| Group | Folder | Made from | For |
| --- | --- | --- | --- |
| `xas2` | `xas2/` | `sonosthesia-audio conformance` | Readers of XAS version 2 ([schemas/xas2.md](../schemas/xas2.md), section 8) |
| `audio` | `audio/` | The pipeline's decoder (librosa over libsndfile) | Audio decoders ([viewer/spec/audio.md](../viewer/spec/audio.md), sections 1 and 2) |
| `track` | `track/` | A synthetic drum pattern written as MP3 and analysed with the `fast` profile | Pairing, the checks, the alignment check |
| `viewer` | `viewer/` | The Qt viewer's own functions, on `xas2/conformance.xas`; the spectrogram from the definition written out in the script | Pages, musical time, the summary, waveform levels, the spectrogram |
| `pages` | `../viewer/spec/pages.json` | The Qt viewer's page table | The page table of the specification |

[viewer/spec/conformance.md](../viewer/spec/conformance.md) lists the
tests and says which file each uses and to what tolerance.

## Rules

- **Regenerate with the change that needs it**, and commit both
  together: a change to the format, to the reader operations, to the
  decoder, or to a rule of the viewer specification that a fixture
  records.
- **Do not regenerate for nothing.** `xas2/conformance.xas` records the
  commit of the pipeline that made it, and the MP3 and Ogg files depend
  on the version of libsndfile, so a fresh run changes bytes even when
  nothing that matters has changed. `git diff --stat fixtures` after a
  run shows what moved; keep only what the change explains.
- **Do not edit a generated file by hand.**
- The Unity reader in `shader-ai-playground` keeps its own copy of
  `xas2/`. After a change to the format or the reader operations,
  regenerate there too.
- A group `export` is planned and not made: a selection and the subset
  of the conformance file it gives, for C15. It waits for the
  pipeline to have the reference ([docs/Phase3.md](../docs/Phase3.md)).
- Nothing here needs a model, a network or an audio device. The whole
  folder is about 1.7 MB.
- The audio files are kept in Git LFS, as every audio file of the
  repository is. A clone made without Git LFS has a few lines of text
  in their place, and a test that decodes one fails: run `git lfs
  install`, then `git lfs pull`.
