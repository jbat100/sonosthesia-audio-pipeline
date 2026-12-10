// The output (viewer/spec/audio.md, sections 5 and 6; window.md, section 9):
// the audio context at the rate of the file, the time being heard, and the
// output device where the browser lets the page choose one.

import { contextTimeNow } from "./clock";

export interface Output {
  ctx: AudioContext | null;
  /** Something worth saying that is not an error: the rate converted. */
  note: string;
  /** Why there is no sound. */
  error: string;
}

/** Made or resumed on a press of play: a browser refuses sound before a gesture. */
export function openOutput(rate: number): Output {
  try {
    return { ctx: new AudioContext({ sampleRate: rate, latencyHint: "interactive" }), note: "", error: "" };
  } catch {
    // the rate refused: the browser's own rate, and it converts
    try {
      const ctx = new AudioContext({ latencyHint: "interactive" });
      return { ctx, note: `the device does not play ${rate} Hz; the audio was resampled to ${ctx.sampleRate} Hz`, error: "" };
    } catch (e) {
      return { ctx: null, note: "", error: `no audio output: ${e instanceof Error ? e.message : String(e)}` };
    }
  }
}

/**
 * The context time being heard now. `getOutputTimestamp().contextTime` is
 * that time by the Web Audio standard, so the output latency is not taken
 * off again (PLAN.md, section 8; the other reading is on `?clock`). Where
 * the browser gives no timestamp, the time of the context less the
 * latencies it reports.
 */
export function heardTime(ctx: AudioContext, performanceNow = performance.now()): number {
  const stamp = ctx.getOutputTimestamp?.();
  let t: number;
  if (stamp && stamp.contextTime !== undefined && stamp.contextTime > 0 && stamp.performanceTime) {
    t = contextTimeNow(stamp, performanceNow);
  } else {
    t = ctx.currentTime - (ctx.outputLatency || 0) - (ctx.baseLatency || 0);
  }
  // a suspended context stops its clock: the time heard cannot run past it
  return Math.min(t, ctx.currentTime);
}

export interface Device {
  id: string;
  label: string;
}

type SinkContext = AudioContext & { setSinkId?: (id: string) => Promise<void> };
type Chooser = MediaDevices & { selectAudioOutput?: () => Promise<MediaDeviceInfo> };

/** Whether this browser lets the page send the audio to another device. */
export function canChooseDevice(): boolean {
  return typeof (AudioContext.prototype as SinkContext).setSinkId === "function";
}

/** The outputs the browser lists; their names may be hidden until permission is given. */
export async function listDevices(): Promise<Device[]> {
  if (!navigator.mediaDevices?.enumerateDevices) return [];
  const all = await navigator.mediaDevices.enumerateDevices();
  return all
    .filter((d) => d.kind === "audiooutput" && d.deviceId && d.deviceId !== "default")
    .map((d, i) => ({ id: d.deviceId, label: d.label || `output ${i + 1}` }));
}

/** Where the browser has its own chooser (Firefox), asks the user for a device. */
export async function askDevice(): Promise<Device | null> {
  const md = navigator.mediaDevices as Chooser | undefined;
  if (!md?.selectAudioOutput) return null;
  const d = await md.selectAudioOutput();
  return { id: d.deviceId, label: d.label };
}

export function hasChooser(): boolean {
  return typeof (navigator.mediaDevices as Chooser | undefined)?.selectAudioOutput === "function";
}

/** Sends the context to a device ("" for the system's default). */
export async function setDevice(ctx: AudioContext, id: string): Promise<void> {
  const c = ctx as SinkContext;
  if (c.setSinkId) await c.setSinkId(id);
}
