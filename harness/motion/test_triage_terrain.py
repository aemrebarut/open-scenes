"""Unit tests for candidate diversity triage, two-axis human preference gate, and heightfield terrain."""

import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from terrain import terrain
from triage import check_diversity, summarize_human_votes


class TestDiversityAndVotes(unittest.TestCase):
    def test_flags_single_mode_and_high_stretch(self):
        spec = {
            "route": [[0.0, 0.0], [9.0, 0.0]],
            "candidates": {
                "a": {"mode": "native", "take": "t1", "source_travel_m": 4.5},
                "b": {"mode": "native", "take": "t1", "source_travel_m": 8.0},
            },
        }
        rep = check_diversity(spec, "test-scene")
        self.assertFalse(rep["diverse"])
        self.assertTrue(any("Low paradigm diversity" in w for w in rep["warnings"]))
        self.assertTrue(any("Low source diversity" in w for w in rep["warnings"]))
        self.assertTrue(any("stretch 2.00x" in w for w in rep["warnings"]))

    def test_passes_multi_paradigm_recipe(self):
        spec = {
            "route": [[0.0, 0.0], [9.0, 0.0]],
            "candidates": {
                "opt": {"mode": "optical", "take": "bandai"},
                "lay": {"mode": "layered", "take": "seedance_8688"},
                "nat": {"mode": "native", "take": "swing_brisk", "source_travel_m": 11.0},
            },
        }
        rep = check_diversity(spec, "test-scene")
        self.assertTrue(rep["diverse"])
        self.assertEqual(rep["warnings"], [])

    def test_refuses_promote_without_human_votes(self):
        with tempfile.TemporaryDirectory() as td:
            res = summarize_human_votes(Path(td) / "human_votes.json", "01c-dusk-corner", min_votes=3)
            self.assertFalse(res["ready"])
            self.assertIn("motion/review/index.html", res["gallery_url"])

    def test_two_axis_vote_ranking(self):
        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / "human_votes.json"
            vp.write_text(
                json.dumps(
                    {
                        "votes": [
                            {"a": "brisk", "b": "seedance", "axis": "natural", "winner": "brisk"},
                            {"a": "brisk", "b": "seedance", "axis": "fit", "winner": "seedance"},
                            {"a": "seedance", "b": "hasty", "axis": "natural", "winner": "seedance"},
                            {"a": "seedance", "b": "hasty", "axis": "fit", "winner": "seedance"},
                            {"a": "brisk", "b": "hasty", "axis": "fit", "winner": "hasty"},
                        ]
                    }
                )
            )
            res = summarize_human_votes(vp, "01c-dusk-corner", min_votes=3)
            self.assertTrue(res["ready"])
            self.assertTrue(res["has_fit_axis"])
            self.assertEqual(res["ranking"][0]["id"], "seedance")

    def test_heightfield_bilinear_interpolation(self):
        # z = 0..10, x = 0..10, height = 0.2*x + 0.5*z
        xs = np.linspace(0.0, 10.0, 11)
        zs = np.linspace(0.0, 10.0, 11)
        XX, ZZ = np.meshgrid(xs, zs)
        grid = 0.2 * XX + 0.5 * ZZ
        fn = terrain({}, [], heightfield={"x_min": 0.0, "x_max": 10.0, "z_min": 0.0, "z_max": 10.0, "grid": grid})
        self.assertAlmostEqual(fn(2.5, 4.25), 0.2 * 2.5 + 0.5 * 4.25, places=6)
        vec = fn(np.array([1.2, 7.8]), np.array([3.4, 9.1]))
        np.testing.assert_allclose(vec, [0.2 * 1.2 + 0.5 * 3.4, 0.2 * 7.8 + 0.5 * 9.1], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
