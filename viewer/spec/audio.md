# Audio

Part of the [XAS viewer specification](README.md). Decoding, the
alignment check, playback, the clock and the output device.

The rule everything here serves: **sample `n` of what is played is tick
`n` of the file.** The Qt viewer had it by construction, because it
decoded with the function the analysis used. An implementation with a
decoder of its own has to earn it (sections 1 and 2) and to check it
(section 3).

## 1. What is decoded

- The whole file is decoded to PCM at **its own sample rate**. A
  decoder that resamples to the rate of the output device, as a browser
  does by default, must be told not to.
- Samples are 32-bit floats, full scale at ±1. Nothing is normalised,
  dithered or limited.
- **The part analysed.** With `start` and `duration` from `source` of
  the descriptor (seconds; 0 and "to the end" when absent or null), the
  samples kept are `first = trunc(start * rate)` and the
  `trunc(duration * rate)` samples from there, or all that follow.
  Without an XAS file the whole file is kept.
- **Channels played.** Two. A mono file is played on both; of a file
  with more than two channels the first two are played.
- **The mono signal** of the spectrogram is the mean of the two channels
  played.
- **Length limit.** The audio is held decoded in memory, so audio longer
  than 45 minutes is not decoded. The message is `<name> is <m> minutes
  long. The viewer holds the audio in memory and does not load more than
  45 minutes.` and the XAS side is still shown. The length is taken from
  the XAS file when there is one, else from the audio file's header.

## 2. Decoders

The reference is what the pipeline does: librosa over libsndfile
(1.2.2 when the fixtures were made). `fixtures/audio/` holds a file in
each format the pipeline can write, and `audio.expected.json` says what
the reference returns for each: the sample rate, the channels, the
length in samples, and the samples at which three clicks fall.

| Format | Requirement |
| --- | --- |
| WAV, AIFF, FLAC | Exact: the length, and every click on its sample |
| MP3 | **Gapless.** The encoder's delay and padding are removed as the LAME or Xing header of the file says, so that the length is that of the audio before encoding and a click falls on the sample it was written at. The reference does this, and the fixture has such a header |
| Ogg Vorbis | The length is exact. A click may fall one sample to either side |
| M4A | No reference: the pipeline hands it to whatever the platform has. The checks decide |

- An MP3 without such a header has no defined start. Decoders differ by
  a constant offset there, which is what section 3 finds.
- The values of the samples of a lossy file may differ in their last
  bits from one decoder to another. Nothing here depends on them.

## 3. The alignment check

Decoders that disagree do so by a constant number of samples. The file
holds what is needed to find it: `mix.peak` is, for each frame, the
highest sample magnitude of the audio around that frame.

### 3.1 The measure

With `x` the audio kept in section 1 (every channel decoded), `hop` the
`analysisHop` of the descriptor, and `S[i]` the values of `mix.peak` in
dB:

```text
m[n]    = the largest |x[c][n]| over the channels c; 0 outside the audio
P[i](d) = 20 * log10(max(m[n + d] for i*hop - hop/2 <= n < i*hop + hop/2)),
          and -80 where that is lower
match(d) = the share of the frames i with S[i] > -60 for which |P[i](d) - S[i]| <= 0.05
```

`d` is the number of samples by which the decoded audio is late: with an
offset `d`, sample `n + d` of the decoded audio is tick `n`.

At the right offset nearly every frame matches. One sample away, the
frames whose highest sample sits at the edge of its block stop matching,
so `match` falls by about `2 / hop` per sample and has a single sharp
maximum. Measured on a synthetic track of 1508 frames: 1.000 at the
right offset, 0.992 one sample away, 0.25 a hop away.

### 3.2 The procedure

1. The check is skipped when the file has no `mix.peak`, when its period
   is not the hop, or when fewer than 200 frames have `S[i] > -60`.
2. `match(d)` is computed for every whole `d` from `-0.1 * rate` to
   `+0.1 * rate` samples. At least 2000 frames are used, spread evenly
   over the track, or all of them when there are fewer. (A sliding
   maximum of `m` over `hop` samples, computed once, makes each `P` a
   single look-up.)
3. `d*` is the offset with the highest match; of equal ones, the
   smallest in magnitude.
4. When `match(d*) >= 0.9` the offset is **trusted**: the viewer treats
   sample `n + d*` of the decoded audio as tick `n`, for playback, for
   the waveform and for the spectrogram. Samples before tick 0 are
   dropped and missing ones are silence.

### 3.3 The result

| Case | Check | Message |
| --- | --- | --- |
| Trusted, `d* = 0` | Passes | `Sample 0 of the audio is tick 0 of the file.` |
| Trusted, `d* != 0` | Fails | `This decoder places the audio <abs(d*)> samples (<ms, one decimal> ms) later than the analysis did; the viewer has moved it to match.` (`earlier` when `d*` is negative) |
| Not trusted | Fails | `The audio does not line up with the analysis (<match(d*) as a percentage> of the frames agree at best); times cannot be trusted.` |

The `length` check of [data.md](data.md), section 4, is made on the
audio as decoded, before any offset is applied.

## 4. Playback

The viewer plays the two channels of section 1 and nothing else. The
engine has a **cursor** (the next sample to play, in ticks) and is
either playing or paused.

| Action | Effect |
| --- | --- |
| Play | From the cursor, with a fade in of 5 ms. At the end of the track, from the start |
| Pause | A fade out of 5 ms, then silence. The output stays open |
| Seek while paused | The cursor moves. Nothing sounds |
| Seek while playing | A fade out of 5 ms at the old place, then a fade in of 5 ms at the new. The two may overlap as a cross-fade |
| Stop | Pause, then seek to 0 |
| End of the track | Playback pauses with the cursor, and the playhead, at the end |
| Scrub: a step of a drag of the playhead while paused | The cursor moves, and a grain is asked for at that place |
| A step of a drag of the playhead while playing | A seek |
| Volume | A gain from 0 to 1, applied to what is played |

**Grains.** A grain is 50 ms of the audio from where the drag is, under
a Hann window. A new grain starts only when the one before has ended and
the drag has moved since it began, so nothing sounds while the drag
rests.

**Fades** are linear. Where the output is filled in blocks shorter than
10 ms, a fade may be shortened to half a block.

**The audio thread.** Where the implementation fills the output itself,
that code only copies samples: it takes no lock, allocates nothing and
calls nothing of the user interface. What the window asks (play, pause,
seek, scrub, gain) reaches it as single values written whole.

## 5. The playhead

The playhead shows what is **heard**, which is not what was last handed
to the device: a block reaches the loudspeaker some time after.

For the block being played, the engine knows the tick of its first
sample and the time, on the clock of the output, at which the device
says that sample is heard. Then, at each frame of the display:

```text
audible tick = block tick + (output time now - block time - offset) * rate
```

- It is never less than the tick at which this run of playback began
  (the cursor at *play*, or the target of the last seek).
- It is never more than the length of the track.
- While paused, the playhead is the cursor exactly.
- After a seek and until the engine has taken it, the playhead shows the
  target.

A platform that reports no time per block gives the same from the number
of samples played, the time of its output clock and the latency it
reports.

**Latency offset.** A setting in milliseconds, from −500 to 2000, 0 by
default: by how much the sound comes later than the device says. Raising
it moves the playhead back. Bluetooth devices need it.

**Without sound.** With an audio file but no output device the window
works: the playhead can be placed, and does not run. Without an audio
file the same holds, and the playhead is a plain value.

## 6. The output device

- The output is opened at the sample rate of the file. When the device
  refuses it, the platform's own conversion is tried; failing that, the
  audio is resampled once to the rate of the device. In every case the
  playhead and the cursor stay in ticks of the file.
- The transport says what was done: `the device does not play <r> Hz;
  the audio was resampled to <d> Hz`. With no device at all it says `no
  audio output: <reason>`.
- A drop-out reported by the device is shown in the transport as
  `audio: <what the device said>`.
- The device is the system's default, one chosen in the *Playback* menu,
  or one named on the command line. Changing it while playing carries
  on from the same place.
- On the desktop the output is asked for a latency of 50 ms.
