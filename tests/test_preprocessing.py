"""python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocessing import MAX_LEN, find_breaths, label_breath, rising_edges, to_fixed_length

TIME = np.arange(1200) / 100
STARTS = (100, 500, 900)


def signals(effort_end):
    """Trois insufflations de 1 s ; l'effort s'arrête à effort_end (s) après le début."""
    flow, pmus = np.full(1200, -0.01), np.zeros(1200)
    for s in STARTS:
        flow[s:s + 100] = 0.8
        flow[s + 100:s + 200] = -0.5
        pmus[s - 10:s + int(effort_end * 100)] = -5
    return flow, pmus


class TestPreprocessing(unittest.TestCase):
    def test_rising_edges_marks_transitions_only(self):
        edges = rising_edges(np.array([False, True, True, False, True]))
        self.assertEqual(edges.tolist(), [1, 4])

    def test_breath_starts_at_insufflation(self):
        breaths = find_breaths(signals(1.0)[0])
        self.assertEqual(len(breaths), 2)
        for (start, end, _), expected in zip(breaths, STARTS):
            self.assertAlmostEqual(start, expected, delta=2)
            self.assertAlmostEqual(end, expected + 100, delta=2)

    def test_baseline_noise_is_not_a_breath(self):
        flow, _ = signals(1.0)
        flow[350:360] = 0.02
        self.assertEqual(len(find_breaths(flow)), 2)

    def test_labels(self):
        for effort_end, expected in ((1.0, "None"), (1.5, "Premature"), (0.5, "Delayed")):
            flow, pmus = signals(effort_end)
            for start, end, _ in find_breaths(flow):
                self.assertEqual(label_breath(TIME, pmus, start, end), expected)

    def test_fixed_length(self):
        flow = paw = np.ones(1200)
        self.assertEqual(to_fixed_length(flow, paw, 0, 200).sum(), 400)
        self.assertEqual(to_fixed_length(flow, paw, 0, 900).shape, (2, MAX_LEN))


if __name__ == "__main__":
    unittest.main()
