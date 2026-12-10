// The entry point. W0: the bench mode (`?bench`), the probes Playwright
// calls (`?probe`) and the clock page (`?clock`). The viewer itself is built
// from W1 on.

import "./style.css";
import { runBench } from "./bench/bench";
import { installProbes } from "./bench/probes";
import { runClock } from "./bench/clockpage";

const params = new URLSearchParams(location.search);
if (params.has("bench")) void runBench(params);
else if (params.has("probe")) installProbes();
else if (params.has("clock")) runClock();
else {
  document.body.innerHTML = `<div class="home"><h1>XAS viewer</h1>
  <p>Milestone W0: measurements only. Nothing to view yet.</p>
  <ul>
    <li><a href="?bench&synthetic=5">Bench, synthetic track of 5 minutes</a> (<a href="?bench&synthetic=5&layout=dense">every lane on view</a>)</li>
    <li><a href="?bench&synthetic=45">Bench, synthetic track of 45 minutes</a> (<a href="?bench&synthetic=45&layout=dense">every lane on view</a>)</li>
    <li><a href="?clock">The clock, on a click track</a></li>
  </ul></div>`;
}
