// The entry point: the viewer, or, for measurements, the bench mode of the
// window (`?bench&xas=`, W8), that of the synthetic track (`?bench&synthetic=`,
// W0), the probes Playwright calls (`?probe`) and the clock page (`?clock`).

import "./style.css";
import { runBench } from "./bench/bench";
import { installProbes } from "./bench/probes";
import { runClock } from "./bench/clockpage";
import { runWindowBench } from "./bench/window";
import { AppWindow, type ViewerProbe } from "./ui/window";

declare global {
  interface Window {
    __viewer?: ViewerProbe;
  }
}

const params = new URLSearchParams(location.search);
if (params.has("bench") && params.has("xas")) void runWindowBench(params);
else if (params.has("bench")) void runBench(params);
else if (params.has("probe")) installProbes();
else if (params.has("clock")) runClock();
else window.__viewer = new AppWindow(document.body).probe();
