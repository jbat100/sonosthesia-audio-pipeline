// Median, 95th percentile and largest of a series of times.

export interface Stats {
  median: number;
  p95: number;
  max: number;
  over8: number;
  over16: number;
}

export function summarise(values: ArrayLike<number>, n: number): Stats {
  const a = Float64Array.from({ length: n }, (_, i) => values[i]).sort();
  const at = (q: number) => (n ? a[Math.min(n - 1, Math.floor(q * (n - 1)))] : 0);
  let over8 = 0;
  let over16 = 0;
  for (let i = 0; i < n; i++) {
    if (a[i] > 8) over8++;
    if (a[i] > 16) over16++;
  }
  const r = (x: number) => Math.round(x * 100) / 100;
  return { median: r(at(0.5)), p95: r(at(0.95)), max: r(n ? a[n - 1] : 0), over8, over16 };
}
