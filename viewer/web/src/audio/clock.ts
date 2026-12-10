// The playhead (viewer/spec/audio.md, section 5; PLAN.md, section 4.5): a pure
// function of the numbers a frame has, tested in Node.

export interface PlaybackRun {
  /** Tick at which this run of playback began (the cursor at play, or the target of a seek). */
  startTick: number;
  /** Context time given to start() for its first sample. */
  startTime: number;
}

/**
 * The tick heard: start tick + (context time - start time - output latency -
 * offset) * rate, never before the start of the run, never past the end.
 * `contextTime` is the context time for now, from getOutputTimestamp. The
 * viewer passes an output latency of 0, since that time is already the one
 * heard (PLAN.md, section 8); `?clock` can compare the two readings.
 */
export function audibleTick(
  run: PlaybackRun,
  contextTime: number,
  outputLatency: number,
  offsetSeconds: number,
  rate: number,
  length: number,
): number {
  const t = run.startTick + (contextTime - run.startTime - outputLatency - offsetSeconds) * rate;
  return Math.min(length, Math.max(run.startTick, t));
}

/** The context time for now, from an output timestamp and the time of the frame. */
export function contextTimeNow(stamp: { contextTime?: number; performanceTime?: number }, performanceNow: number): number {
  return (stamp.contextTime ?? 0) + (performanceNow - (stamp.performanceTime ?? performanceNow)) / 1000;
}
