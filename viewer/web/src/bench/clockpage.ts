// W0, "Is the clock good?" (P14): `?clock`. A click track made in the page,
// played with nodes, and a playhead drawn from the arithmetic of PLAN.md,
// section 4.5, over the clicks. A person judges by eye and ear: the square
// lights as the playhead crosses a click, and the sound should come with it.
//
// Two readings of the formula can be compared: not subtracting outputLatency,
// as the viewer does since getOutputTimestamp's contextTime is meant to be the
// time being heard already (PLAN.md, section 8), or subtracting it, as the
// plan first wrote it.

import { audibleTick, contextTimeNow } from "../audio/clock";

const RATE = 48000;
const SECONDS = 60;
const EVERY = 0.5;

export function runClock(): void {
  document.body.innerHTML = `
    <div class="clock">
      <p>A click every ${EVERY} s, louder every fourth. The square lights when the playhead crosses a click.
      Use a wired output. P14: the light and the sound within 10 ms.</p>
      <p><button id="play">Play</button> <button id="stop">Stop</button>
      <label><input type="checkbox" id="lat"> subtract outputLatency</label>
      <label>offset (ms) <input type="number" id="off" value="0" step="5" style="width:5em"></label></p>
      <p id="info"></p>
      <canvas id="c" width="1200" height="160"></canvas>
      <div id="flash"></div>
    </div>`;
  const canvas = document.getElementById("c") as HTMLCanvasElement;
  const g = canvas.getContext("2d")!;
  const flash = document.getElementById("flash")!;
  const info = document.getElementById("info")!;
  const lat = document.getElementById("lat") as HTMLInputElement;
  const off = document.getElementById("off") as HTMLInputElement;

  let ctx: AudioContext | null = null;
  let src: AudioBufferSourceNode | null = null;
  let run = { startTick: 0, startTime: 0 };
  let playing = false;
  const length = RATE * SECONDS;

  const track = (c: AudioContext): AudioBuffer => {
    const b = c.createBuffer(2, length, RATE);
    for (let ch = 0; ch < 2; ch++) {
      const d = b.getChannelData(ch);
      for (let k = 0; k * EVERY < SECONDS; k++) {
        const at = Math.round(k * EVERY * RATE);
        const amp = k % 4 === 0 ? 0.9 : 0.5;
        for (let i = 0; i < 96 && at + i < length; i++) d[at + i] = amp * (1 - i / 96) * (i % 2 ? -1 : 1);
      }
    }
    return b;
  };

  document.getElementById("play")!.onclick = async () => {
    ctx ??= new AudioContext({ sampleRate: RATE, latencyHint: "interactive" });
    await ctx.resume();
    src?.stop();
    src = ctx.createBufferSource();
    src.buffer = track(ctx);
    src.connect(ctx.destination);
    const when = ctx.currentTime + 0.1;
    src.start(when, 0);
    run = { startTick: 0, startTime: when };
    playing = true;
  };
  document.getElementById("stop")!.onclick = () => {
    src?.stop();
    playing = false;
  };

  let lastLit = -1;
  const frame = () => {
    requestAnimationFrame(frame);
    if (!ctx || !playing) return;
    const now = contextTimeNow(ctx.getOutputTimestamp(), performance.now());
    const latency = lat.checked ? ctx.outputLatency || 0 : 0;
    const tick = audibleTick(run, now, latency, Number(off.value) / 1000, RATE, length);
    const s = tick / RATE;
    info.textContent = `${s.toFixed(3)} s   baseLatency ${(ctx.baseLatency * 1000).toFixed(1)} ms   outputLatency ${((ctx.outputLatency || 0) * 1000).toFixed(1)} ms`;
    // 4 s on view, playhead at the middle
    const w = canvas.width;
    const h = canvas.height;
    g.fillStyle = "#191919";
    g.fillRect(0, 0, w, h);
    const t0 = s - 2;
    for (let k = Math.ceil(t0 / EVERY); k * EVERY < t0 + 4; k++) {
      const x = ((k * EVERY - t0) / 4) * w;
      g.fillStyle = k % 4 === 0 ? "#338ced" : "#9c9c9c";
      g.fillRect(x - 1, 20, 3, h - 40);
    }
    g.fillStyle = "#fbb315";
    g.fillRect(w / 2, 0, 2, h);
    const k = Math.floor(s / EVERY);
    const since = s - k * EVERY;
    const lit = since < 0.06 ? k : -1;
    if (lit !== lastLit) {
      flash.style.background = lit >= 0 ? (lit % 4 === 0 ? "#338ced" : "#efefef") : "#191919";
      lastLit = lit;
    }
  };
  requestAnimationFrame(frame);
}
