import unittest

import numpy as np

from sonosthesia_audio_pipeline import ops

PERIOD = 0.01


def _brute(values, width, alignment, shape, statistic):
    """Windowed statistic written out frame by frame from the definition."""
    n = len(values)
    offsets = ops.window_frames(width, PERIOD, alignment)
    weights = ops.window_weights(offsets, alignment, shape)
    out = np.zeros(n)
    for i in range(n):
        idx = i + offsets
        ok = (idx >= 0) & (idx < n)
        v, w, k = values[idx[ok]], weights[ok], offsets[ok] * PERIOD
        if statistic == "mean":
            out[i] = (v * w).sum() / w.sum()
        elif statistic == "maximum":
            out[i] = v.max()
        elif statistic == "minimum":
            out[i] = v.min()
        else:
            if len(v) < 2:
                out[i] = 0.0
                continue
            km, vm = (w * k).sum() / w.sum(), (w * v).sum() / w.sum()
            den = (w * (k - km) ** 2).sum()
            out[i] = (w * (k - km) * (v - vm)).sum() / den if den > 1e-12 else 0.0
    return out


class Windows(unittest.TestCase):
    def test_matches_definition(self):
        rng = np.random.default_rng(3)
        values = rng.normal(size=300).cumsum()
        for alignment in ops.ALIGNMENTS:
            for shape in ops.SHAPES:
                for statistic in ops.STATISTICS:
                    for width in (0.01, 0.05, 0.33):
                        got = ops.window_series(values, PERIOD, width, alignment, shape, statistic)
                        want = _brute(values, width, alignment, shape, statistic)
                        np.testing.assert_allclose(
                            got, want, atol=1e-7, rtol=1e-7,
                            err_msg=f"{alignment} {shape} {statistic} {width}")

    def test_alignment_uses_past_or_future(self):
        step = np.concatenate([np.zeros(100), np.ones(100)])
        trailing = ops.window_series(step, PERIOD, 0.2, "trailing")
        leading = ops.window_series(step, PERIOD, 0.2, "leading")
        centred = ops.window_series(step, PERIOD, 0.2, "centred")
        self.assertEqual(trailing[99], 0.0)            # no knowledge of the step before it
        self.assertGreater(leading[90], 0.4)           # sees it coming
        self.assertAlmostEqual(centred[100], 0.5, delta=0.06)
        self.assertEqual(leading[100], 1.0)

    def test_per_frame_width_and_offset(self):
        values = np.arange(200, dtype=float)
        width = np.where(np.arange(200) < 100, 0.05, 0.2)
        got = ops.window_series(values, PERIOD, width, "trailing")
        np.testing.assert_allclose(got[50], np.mean(values[46:51]))
        np.testing.assert_allclose(got[150], np.mean(values[131:151]))
        shifted = ops.window_series(values, PERIOD, 0.01, offset=0.1)
        self.assertEqual(shifted[20], 30.0)

    def test_slope_of_a_ramp(self):
        ramp = 3.0 * np.arange(400) * PERIOD
        for alignment in ops.ALIGNMENTS:
            slope = ops.window_series(ramp, PERIOD, 0.5, alignment, "gaussian", "slope")
            np.testing.assert_allclose(slope[60:-60], 3.0, rtol=1e-6)


class Sampling(unittest.TestCase):
    def test_linear_step_wrap(self):
        v = np.array([0.0, 1.0, 3.0])
        np.testing.assert_allclose(ops.sample(v, 0.0, 1.0, [0.5, 1.5, 9.0, -1.0]), [0.5, 2.0, 3.0, 0.0])
        np.testing.assert_allclose(ops.sample(v, 0.0, 1.0, [0.5, 1.99], "step"), [0.0, 1.0])
        phase = np.array([0.8, 0.1])                   # crosses the wrap point
        got = ops.sample(phase, 0.0, 1.0, [0.5], "wrap", 1.0)
        np.testing.assert_allclose(got, [0.95])
        np.testing.assert_allclose(ops.sample(v, 2.0, 0.5, [2.25]), [0.5])


class Proximity(unittest.TestCase):
    def test_since_and_until(self):
        starts = np.array([1.0, 2.0, 4.0])
        t = np.array([0.5, 1.0, 1.5, 4.0, 5.0])
        np.testing.assert_allclose(ops.since_previous(starts, t, -1), [-1, 0, 0.5, 0, 1])
        np.testing.assert_allclose(ops.until_next(starts, t, -1), [0.5, 1.0, 0.5, -1, -1])

    def test_segments(self):
        starts, ends = np.array([0.0, 2.0, 5.0]), np.array([2.0, 4.0, 6.0])
        t = np.array([1.0, 2.0, 4.5, 5.5, 7.0])
        np.testing.assert_array_equal(ops.segment_index(starts, ends, t), [0, 1, -1, 2, -1])
        np.testing.assert_allclose(ops.progress(starts, ends, t), [0.5, 0.0, 0.0, 0.5, 0.0])


class Envelopes(unittest.TestCase):
    def test_shape(self):
        t = np.arange(0, 3, 0.001)
        env = ops.envelope_series(t, [1.0], [0.8], attack=0.1, hold=0.2, decay=0.5, lead=0.0)
        at = lambda x: env[int(round(x * 1000))]
        self.assertEqual(at(0.99), 0.0)
        self.assertAlmostEqual(at(1.05), 0.4, places=2)
        self.assertAlmostEqual(at(1.2), 0.8, places=6)
        self.assertAlmostEqual(at(1.55), 0.4, places=2)
        self.assertEqual(at(1.9), 0.0)

    def test_lead_starts_early(self):
        t = np.arange(0, 3, 0.001)
        env = ops.envelope_series(t, [1.0], [1.0], attack=0.2, hold=0.0, decay=0.3, lead=0.2)
        self.assertAlmostEqual(env[900], 0.5, places=2)     # half-way up before the event
        self.assertAlmostEqual(env[1000], 1.0, places=2)    # peak on the event

    def test_combine(self):
        t = np.arange(0, 2, 0.01)
        args = dict(attack=0.0, hold=0.5, decay=0.0, lead=0.0)
        self.assertEqual(ops.envelope_series(t, [0.5, 0.7], [1, 1], **args).max(), 1.0)
        self.assertEqual(ops.envelope_series(t, [0.5, 0.7], [1, 1], combine="sum", **args).max(), 2.0)

    def test_curves_have_fixed_ends(self):
        for curve in ops.CURVES:
            self.assertAlmostEqual(float(ops.curve_rise(np.array(0.0), curve)), 0.0)
            self.assertAlmostEqual(float(ops.curve_rise(np.array(1.0), curve)), 1.0)
            self.assertAlmostEqual(float(ops.curve_fall(np.array(0.0), curve)), 1.0)
            self.assertAlmostEqual(float(ops.curve_fall(np.array(1.0), curve)), 0.0)

    def test_rate(self):
        t = np.arange(0, 10, 0.1)
        events = np.arange(0, 10, 0.25)                # 4 per second
        rate = ops.rate_series(t, events, 2.0, "centred")
        np.testing.assert_allclose(rate[20:80], 4.0, atol=0.51)


if __name__ == "__main__":
    unittest.main()
