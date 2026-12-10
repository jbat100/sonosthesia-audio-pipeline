// The worker's global scope, typed without the WebWorker library (which
// cannot be combined with the DOM one in a single program).

export interface WorkerScope<In> {
  onmessage: ((e: MessageEvent<In>) => void) | null;
  postMessage(message: unknown, transfer?: Transferable[]): void;
}

export function workerScope<In>(): WorkerScope<In> {
  return self as unknown as WorkerScope<In>;
}
