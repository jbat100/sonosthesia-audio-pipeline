// Sizes of the window (window.md, section 1; drawing.md, section 1) and the
// stacking of lanes. Pure: no DOM here, so that a test can run it.

export const PAGE_LIST = 120;
export const SIDE_PANEL = 280;
export const AXIS_WIDTH = 104;
export const CAPTION = 17;
export const GAP = 2;
export const RULER = 46;
export const TOOLBAR = 32;

export interface LaneBox {
  /** Top of the caption, from the top of the lanes' content. */
  top: number;
  /** Top of the plot, from the top of the lanes' content. */
  plotTop: number;
  /** Height of the plot. */
  plotHeight: number;
}

/**
 * Stacks lanes of the given heights (plots, without captions) in a column
 * `available` pixels tall. Each takes its height and its caption, with 2
 * pixels between them; when the page is shorter than the column the lanes
 * grow in proportion to their heights (the Qt viewer's stretch factors);
 * when it is taller, it scrolls. Pixels are whole.
 */
export function stackLanes(heights: number[], available: number): { boxes: LaneBox[]; total: number } {
  const rows = heights.map((h) => h + CAPTION);
  const natural = rows.reduce((a, b) => a + b, 0) + GAP * Math.max(0, rows.length - 1);
  const extra = Math.max(0, available - natural);
  const weight = rows.reduce((a, b) => a + b, 0);
  const boxes: LaneBox[] = [];
  let y = 0;
  let given = 0;
  for (let i = 0; i < rows.length; i++) {
    // whole pixels, the remainder to the last lane
    const share = i === rows.length - 1 ? extra - given : weight > 0 ? Math.floor((extra * rows[i]) / weight) : 0;
    given += share;
    const row = rows[i] + share;
    boxes.push({ top: y, plotTop: y + CAPTION, plotHeight: row - CAPTION });
    y += row + GAP;
  }
  return { boxes, total: Math.max(0, y - GAP) };
}
