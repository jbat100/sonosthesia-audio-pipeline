import type { BenchResult } from "../../src/bench/bench";
declare global {
  interface Window {
    __benchResult?: BenchResult;
    __benchError?: string;
  }
}
export {};
