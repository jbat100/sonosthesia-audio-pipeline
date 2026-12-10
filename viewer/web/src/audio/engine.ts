// Playback (viewer/spec/audio.md, sections 4 and 5; PLAN.md, section 4.5),
// with nodes only, so that the browser's audio thread does the work and
// drawing cannot make it stutter.
//
// Positions are ticks: samples of the buffer, in which sample n is tick n.
// The engine takes its context and its clock as parameters: a test drives it
// on an OfflineAudioContext, choosing the context time of each action before
// rendering (C13).

import { audibleTick, type PlaybackRun } from "./clock";

/** Fades on play, pause and seek, in seconds. Linear. */
export const FADE = 0.005;
/** Length of a scrub grain, in seconds. */
export const GRAIN = 0.05;
const HANN_POINTS = 512;

interface Voice {
  src: AudioBufferSourceNode;
  gain: GainNode;
  startTime: number;
  /** Stopped by us: its end is not the end of the track. */
  stopped: boolean;
}

export class Engine {
  readonly rate: number;
  readonly length: number;
  private readonly out: GainNode;
  private voice: Voice | null = null;
  private playing_ = false;
  private cursor_ = 0;
  private run: PlaybackRun = { startTick: 0, startTime: 0 };
  private grainEnd = -Infinity;
  private grainTick = -1;
  private scrubTick = -1;
  private readonly hann: Float32Array;
  private closed = false;
  /** Called when playback reaches the end of the track by itself. */
  onEnd: (() => void) | null = null;

  constructor(
    readonly ctx: BaseAudioContext,
    readonly buffer: AudioBuffer,
    /** The context time at which an action takes effect: now, for a live context. */
    private readonly now: () => number = () => ctx.currentTime,
  ) {
    this.rate = buffer.sampleRate;
    this.length = buffer.length;
    this.out = ctx.createGain();
    this.out.connect(ctx.destination);
    this.hann = new Float32Array(HANN_POINTS);
    for (let i = 0; i < HANN_POINTS; i++) this.hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (HANN_POINTS - 1));
  }

  get playing(): boolean {
    return this.playing_;
  }

  /** The next sample to play. */
  get cursor(): number {
    return this.playing_ ? this.tickAt(this.now()) : this.cursor_;
  }

  /** The run of playback under way: its first tick and the context time of its start. */
  get playbackRun(): PlaybackRun {
    return this.run;
  }

  private tickAt(t: number): number {
    const tick = Math.round(this.run.startTick + (t - this.run.startTime) * this.rate);
    return Math.min(this.length, Math.max(this.run.startTick, tick));
  }

  private clamp(tick: number): number {
    return Math.min(this.length, Math.max(0, Math.round(tick)));
  }

  play(): void {
    if (this.playing_ || this.closed) return;
    if (this.cursor_ >= this.length) this.cursor_ = 0;
    this.start(this.cursor_, this.now());
    this.playing_ = true;
  }

  pause(): void {
    if (!this.playing_) return;
    const t = this.now();
    this.cursor_ = this.tickAt(t);
    this.fadeOut(t);
    this.playing_ = false;
  }

  toggle(): void {
    if (this.playing_) this.pause();
    else this.play();
  }

  stop(): void {
    this.pause();
    this.seek(0);
  }

  /** Paused: the cursor moves and nothing sounds. Playing: out of the old place, into the new. */
  seek(tick: number): void {
    const target = this.clamp(tick);
    if (!this.playing_) {
      this.cursor_ = target;
      return;
    }
    const t = this.now();
    this.fadeOut(t);
    this.start(target, t);
  }

  /** A step of a drag of the playhead: a seek, and a grain while paused. */
  scrub(tick: number): void {
    this.seek(tick);
    if (this.playing_) return;
    this.scrubTick = this.cursor_;
    this.grain();
  }

  /** The gain, from 0 to 1. */
  setVolume(v: number): void {
    this.out.gain.value = Math.min(1, Math.max(0, v));
  }

  /**
   * The tick heard (audio.md, section 5): `heard` is the context time being
   * heard now, and `offset` the latency offset in seconds. While paused, the
   * cursor exactly; after a seek, the target until it is heard.
   */
  playhead(heard: number, offset = 0): number {
    if (!this.playing_) return this.cursor_;
    return audibleTick(this.run, heard, 0, offset, this.rate, this.length);
  }

  close(): void {
    this.closed = true;
    if (this.playing_) this.pause();
    this.out.disconnect();
  }

  // ------------------------------------------------------------------ nodes

  private start(tick: number, t: number): void {
    const src = this.ctx.createBufferSource();
    src.buffer = this.buffer;
    const gain = this.ctx.createGain();
    gain.gain.setValueAtTime(0, t);
    gain.gain.linearRampToValueAtTime(1, t + FADE);
    src.connect(gain).connect(this.out);
    const voice: Voice = { src, gain, startTime: t, stopped: false };
    src.onended = () => {
      src.disconnect();
      gain.disconnect();
      if (voice.stopped || this.voice !== voice) return;
      // the end of the track: paused there
      this.voice = null;
      this.playing_ = false;
      this.cursor_ = this.length;
      this.onEnd?.();
    };
    src.start(t, tick / this.rate);
    this.voice = voice;
    this.run = { startTick: tick, startTime: t };
  }

  private fadeOut(t: number): void {
    const v = this.voice;
    if (!v) return;
    v.stopped = true;
    this.voice = null;
    // a fade out waits for the fade in to finish, so no event is cancelled
    const from = Math.max(t, v.startTime + FADE);
    v.gain.gain.setValueAtTime(1, from);
    v.gain.gain.linearRampToValueAtTime(0, from + FADE);
    v.src.stop(from + FADE);
  }

  /** A grain starts when the one before has ended and the drag has moved since it began. */
  private grain(): void {
    if (this.playing_ || this.closed) return;
    const t = this.now();
    if (t < this.grainEnd || this.scrubTick === this.grainTick || this.scrubTick < 0) return;
    const tick = this.scrubTick;
    const src = this.ctx.createBufferSource();
    src.buffer = this.buffer;
    const gain = this.ctx.createGain();
    // no other event may fall within the curve: its first value is 0
    gain.gain.value = 0;
    gain.gain.setValueCurveAtTime(this.hann, t, GRAIN);
    src.connect(gain).connect(this.out);
    src.onended = () => {
      src.disconnect();
      gain.disconnect();
      this.grain();
    };
    src.start(t, tick / this.rate, GRAIN);
    this.grainTick = tick;
    this.grainEnd = t + GRAIN;
  }
}
