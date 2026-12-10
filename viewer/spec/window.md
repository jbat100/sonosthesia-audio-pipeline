# The window

Part of the [XAS viewer specification](README.md). The parts of the
window, what the mouse and the keys do, the follow modes, the settings,
and what differs between a desktop program and a page in a browser.

## 1. Parts

```text
+----------------------------------------------------------------------+
| menu (desktop)                                                       |
+----------------------------------------------------------------------+
| transport: |< > []  00:42.180  bar 12.3.2  126.0 /min   switches vol |
+----------------------------------------------------------------------+
| navigator: the whole track, sections, frame of the view, playhead    |
+--------+--------------------------------------------------+----------+
| pages  | banner (only when something is wrong)            | Now      |
|        | header of the page (stem, height, spectrogram)   |          |
|        | ruler                                            | Cursor   |
|        | lanes                                            |          |
|        |   (Overview: the summary under them)             | Selection|
|        |   (All: the tree of streams beside them)         |          |
+--------+--------------------------------------------------+----------+
| status: messages                              reloaded at 14:02:11   |
+----------------------------------------------------------------------+
```

| Part | Holds | Specified in |
| --- | --- | --- |
| Transport | Section 2 | Here |
| Navigator | The whole track | [drawing.md](drawing.md), section 8 |
| Page list | The pages the file has streams for | [pages.md](pages.md), section 3 |
| Header | The choices of the page | Section 4 |
| Banner | What is wrong with the pair | Section 5 |
| Ruler and lanes | The page on view | [drawing.md](drawing.md) |
| Side panel | Now, Cursor, Selection: three tables of a name and a value | [data.md](data.md), sections 7 to 9 |
| Summary | Four tabs under the lanes of the overview | [data.md](data.md), section 10 |
| Tree | Under "All", every stream with a tick box | [pages.md](pages.md), section 6 |
| Status bar | Messages, and when the file was last reloaded | [data.md](data.md), sections 2 and 5 |
| Export panel | Over the window when asked for: the choice of what a subset keeps | [export.md](export.md), section 4 |

The page list is about 120 pixels wide and the side panel about 280.
The boundaries between the page list, the page and the side panel can
be dragged, as can those between the lanes and the summary and between
the tree and the lanes.

## 2. The transport

From the left:

- **Back to the start**, **play or pause**, **stop**.
- **The position**, as the clock text and, with a metre map, as `bar
  <bar.beat.pulse>` ([data.md](data.md), section 6).
- **The tempo**, `<pulses per minute, one decimal> /min`, when the file
  has it.
- **Normalised**: continuous lanes are drawn through their `range`,
  from 0 to 1, in place of their unit ([drawing.md](drawing.md),
  section 4.1). Stems share the range of the mix for loudness and
  bands, and this is where that shows.
- **Bar lines**: the grid of [drawing.md](drawing.md), section 7.
- **Follow**: `off`, `page` or `centred` (section 6).
- **Volume**, from 0 to 100%.
- **The state of the audio output**, in the secondary ink
  ([audio.md](audio.md), section 6).

The position text is refreshed at least 30 times a second while
playing, and at once on a seek. The controls of the transport do not
take the keyboard: Space plays or pauses wherever the pointer last
clicked.

## 3. The range on view

One range `[t0, t1]` belongs to the window. Every lane, the ruler and
the frame of the navigator show it, and it stays when the page changes.

- With `pad` 2% of the duration: the width is kept between 0.01 s and
  `duration + 2 * pad`, and `t0` between `-pad` and `duration + pad -
  width`.
- A new track is shown whole, from 0 to its duration. A reload keeps
  the range ([data.md](data.md), section 5).

## 4. The header of a page

Shown when the page has something to choose:

- **Stem**, on a per-stem page: the stems offered
  ([pages.md](pages.md), section 3). The waveform and the spectrogram
  stay those of the mix.
- **Height**, for each lane with the option `choice`: `automatic`, each
  attribute of the lane's stream, or `none`
  ([drawing.md](drawing.md), section 4.2).
- **Spectrogram under the notes**, on a page with a `toggle` layer.

A choice redraws the page. The stem and the height are kept per page
and per lane for as long as the track is on view, reloads included; the
spectrogram switch is a setting.

## 5. The banner

A strip above the page in the warning colour (background `#2a2416`, a
bar of 3 pixels on its left), with a line per problem, each begun with
`⚠`. It is hidden when there is none. The problems are, in order: the
error of the XAS file, the error of the audio, the note of the pairing
([data.md](data.md), section 1), and the message of each failed check
([data.md](data.md), section 4).

## 6. Follow modes

Applied on each frame while playing, and not while the playhead is
being dragged:

| Mode | Effect |
| --- | --- |
| `off` | The view stays where it is |
| `page` | When the playhead is outside `[t0, t1)`, the view jumps so that the playhead is at its left edge, keeping its width |
| `centred` | The view is centred on the playhead on every frame: the playhead stays in the middle and the lanes move |

Centred follow is the test of an implementation: it moves every lane on
every frame, and must stay within the budget of
[performance.md](performance.md).

## 7. Input

| Input | Effect |
| --- | --- |
| Wheel over a lane or the ruler | Zoom about the time under the pointer: a notch scales the width of the range by about 0.75 or 1.33 |
| Horizontal scroll (a trackpad) | Pan |
| Drag in a lane | Pan |
| Click in the ruler or the navigator | Seek |
| Drag the playhead | Scrub while paused, a continuous seek while playing ([audio.md](audio.md), section 4) |
| Click in a lane | Select the record or the stream ([drawing.md](drawing.md), section 9) |
| Move over a lane | The Cursor panel follows ([data.md](data.md), section 8) |
| Drag the frame of the navigator, or an edge of it | Move or zoom the view |
| Drop files on the window | Open them ([data.md](data.md), section 1) |

| Key | Effect |
| --- | --- |
| Space | Play or pause |
| Home | Seek to the start |
| Left, Right | Seek to the previous or the next record of the lane under the pointer (below) |
| N | Normalised, on or off |
| B | Bar lines, on or off |
| F | The next follow mode: off, page, centred |
| Ctrl+0 | The whole track |
| Ctrl+=, Ctrl+- | Halve or double the width of the range, about the playhead when it is on view, else about the middle |
| F5 | Load the files again ([data.md](data.md), section 5) |
| Ctrl+O | Open |
| Ctrl+E | Export subset: the panel of [export.md](export.md), section 4.1 |
| Ctrl+Shift+E | Export again ([export.md](export.md), section 4.3) |
| F1 | The list of mouse actions and keys, with the version of the viewer |

On macOS the Command key stands for Ctrl.

**Left and Right.** The times are the records of the lane under the
pointer ([drawing.md](drawing.md), section 9); the bar lines when that
lane has none or the pointer is over no lane. The target is the last
time before `t - 0.0001` or the first after `t + 0.0001`, with `t` the
playhead. When there is no such time, or no times at all, the playhead
moves by 5 seconds.

A seek is kept between 0 and the duration.

**Menus** (desktop), which also reach everything above: *File* (Open,
Reload, Quit), *View* (Normalised, Bar and beat lines, Whole track,
Zoom in, Zoom out, Follow: next mode), *Playback* (Play or pause, Back
to the start, Stop, Previous record, Next record, Output device,
Latency offset), *Help* (Keys and mouse). *File* also has *Export
subset…* and *Export again* ([export.md](export.md), section 4),
between *Reload* and *Quit*.

## 8. Settings

Kept between runs:

| Setting | Default |
| --- | --- |
| The size and place of the window, and the widths of its parts | 1500 by 950 |
| Volume | 100% |
| Latency offset, in ms | 0 |
| Output device | The system's default |
| Follow mode | `off` |
| Normalised | Off |
| Bar lines | Off |
| Spectrogram under the notes | On |
| The folder of the last file opened (desktop) | None |

The page, the range, the stems and heights chosen and the ticks of the
"All" page belong to a track. They are kept over a reload and not
between runs.

## 9. Hosts

| Subject | Desktop | Browser |
| --- | --- | --- |
| Starting | A command: `[audio] [xas]`, with `--device <number or name>`, `--list-devices`, `--no-watch` and `--version`. A bad pair is refused with its message and status 2 before a window opens | A URL. The window opens empty |
| Opening | A dialog that takes one or two files; files dropped on the window | A file picker; files or a folder dropped on the page; a folder granted once and remembered where the browser allows |
| The other side of a pair | Looked for in the folder of the file | Looked for among what was handed over: the files dropped together, or the folder granted. Failing that the note of [data.md](data.md), section 1, names the file to open |
| Reload on change | The file is watched | The file is read again once a second through its handle, where the browser gives handles that can be read again. Where it does not, there is no watching: *Reload* asks for the file again, and the status bar says `this browser cannot watch the file` |
| Output device | Any device of the system, from the menu or the command line | The default, and the others where the browser lets the page choose |
| Sample rate of the output | [audio.md](audio.md), section 6 | The audio context is opened at the rate of the file and the browser converts |
| Keys | As section 7 | As section 7. The page takes Ctrl+O, Ctrl+E, F5, F1 and the zoom keys from the browser where the browser allows; each of those actions is also on a button or in a menu of the page |
| Settings | The platform's own store | The browser's local storage |
| Saving a subset or a selection | A save dialog | [export.md](export.md), section 5 |
| Quit | Ctrl+Q | The tab is closed |

Everything else in this specification holds for both.
