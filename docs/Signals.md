# Signals

What an XAS v2 file can contain. Names are what a consumer asks a reader for.
Run `sonosthesia-audio inspect <file> -v` to see what a given file holds.

Two rules apply throughout:

- **Facts are stored as measured.** Continuous signals have one value per
  analysis frame (hop 512 samples, about 11 ms) with no smoothing, unless a
  window is declared for them. Smoothing, envelopes and anticipation are
  applied by the reader, or baked on request ([Recipes](Recipes.md)).
- **Stems are namespaces.** `mix.` is the full track. Each stem has the same
  signals under its own name (`drums.`, `bass.`, …). Stem names come from the
  supplied stem files, or are `drums`, `bass`, `other`, `vocals` when the
  pipeline separates the track itself.

In the tables, *live* says whether the value could also be computed from a
live input (`yes`), or needs the whole track or the future (`no`).

## Signal descriptors

Stream `<stem>.features`, one frame per hop. For stems the values are stored
as `uint16`; loudness, peak and band levels of a stem are normalised with the
range of the mix so that stems compare with each other.

| Signal | Unit | Meaning | Live |
| --- | --- | --- | --- |
| `<stem>.loudness` | LUFS | K-weighted loudness of the frame (ITU-R BS.1770 weighting, 46 ms window). Floor −70. | yes |
| `<stem>.peak` | dB | Highest sample magnitude in the frame. | yes |
| `<stem>.band.sub` | dB | Level in 20–60 Hz. | yes |
| `<stem>.band.bass` | dB | 60–250 Hz. | yes |
| `<stem>.band.lowmid` | dB | 250–500 Hz. | yes |
| `<stem>.band.mid` | dB | 500–2000 Hz. | yes |
| `<stem>.band.highmid` | dB | 2–4 kHz. | yes |
| `<stem>.band.presence` | dB | 4–6 kHz. | yes |
| `<stem>.band.air` | dB | 6–20 kHz. | yes |
| `<stem>.brightness` | Hz | Spectral centroid. 0 in silence. | yes |
| `<stem>.spread` | Hz | Spectral spread around the centroid. | yes |
| `<stem>.rolloff` | Hz | Frequency below which 85 % of the energy lies. | yes |
| `<stem>.noisiness` | 0–1 | Spectral flatness: 0 for a pure tone, towards 1 for noise. | yes |
| `<stem>.flux` | dB | Mean rise of the log-mel spectrum since the previous frame. | yes |
| `mix.percussiveness` | 0–1 | Share of percussive energy (median-filter separation, window 31 frames, centred). | no |
| `mix.width` | 0–1 | Stereo width: side energy over total. 0 for mono. | yes |
| `mix.balance` | −1–1 | Left (−1) to right (+1) energy balance. | yes |
| `mix.roughness` | 0–1 | Sensory dissonance between the strongest spectral peaks. | yes |
| `mix.spectrum` | dB | 24 mel bands from 30 Hz to 16 kHz, as one vector component (`uint8`). | yes |

The bands are contiguous and all come from one STFT, so they share one time
base and carry no filter delay.

Descriptor metadata: `integratedLoudness` (LUFS, whole track),
`stemLoudness` (per stem), `bands` (the band edges).

## Onsets

Event stream `<stem>.onsets`, point events. `mix.onsets` has four channels:
`full`, `low` (below 200 Hz), `mid` (200 Hz to 4 kHz) and `high` (above
4 kHz), detected independently. Stems have the `full` channel only.

| Field | Meaning |
| --- | --- |
| start | Onset time. Refined below one frame and corrected for the analysis window; on synthetic material the error is within 4 ms. |
| duration | Time until the level has fallen 20 dB from the onset's peak, or until the next onset. |
| `strength` | Size of the spectral rise, relative to the strongest onsets of the stream (about 1 for those). |
| `level` | Peak level of the onset in dB (uncalibrated; compare within a stream). |
| `attack` | Rise time in seconds. |
| `brightness` | Spectral centroid at the peak, in Hz. |

Detection is relative to the level of the track: sound more than 60 dB below
the loudest content of the mix does not produce onsets. A file that starts
with sound does not get an onset at time 0.
