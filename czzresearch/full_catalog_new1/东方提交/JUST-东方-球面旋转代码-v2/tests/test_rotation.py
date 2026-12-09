"""Regression coverage for the continuous focal-plane rotation search."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from legacy_rotation import solve_rotation as solve_legacy
from rotation import CAMERA_OFFSET_DEG, FOV_CHORD, camera_xyz, sky_basis, solve_rotation


RA, DEC = 45.53971179961374, 0.5346052138649569
BASE = np.arange(0, 360, 90)


def guide_tree(position_angles, separations):
    center, north, east = sky_basis(RA, DEC)
    angles = np.deg2rad(position_angles)[:, None]
    radii = np.deg2rad(separations)[:, None]
    tangent = np.cos(angles) * north + np.sin(angles) * east
    return cKDTree((np.cos(radii) * center + np.sin(radii) * tangent).astype(np.float32))


class RotationSearchTest(unittest.TestCase):
    def test_recovers_field_missed_by_approximate_search(self):
        tree = guide_tree(
            [40.62684455, 130.38986993, 220.33409271, 310.13786021],
            [0.6514127692, 0.7210362517, 0.6761532488, 0.6528986013],
        )
        self.assertIsNone(solve_legacy(tree, RA, DEC)[0])
        angle, counts, nearby = solve_rotation(tree, RA, DEC)
        self.assertAlmostEqual(angle, 39.723, places=3)
        self.assertEqual((counts, nearby), ((1, 1, 1, 1), 4))
        points = camera_xyz(*sky_basis(RA, DEC), BASE + angle)
        np.testing.assert_array_equal(tree.query_ball_point(points, FOV_CHORD, return_length=True), counts)

    def test_fewer_than_four_guides_cannot_fill_all_cameras(self):
        tree = guide_tree(BASE[:3], [CAMERA_OFFSET_DEG] * 3)
        self.assertEqual(solve_rotation(tree, RA, DEC), (None, None, 3))

    def test_negative_angles_cross_the_zero_position_angle(self):
        tree = guide_tree(BASE - 10, [CAMERA_OFFSET_DEG] * 4)
        angle, counts, _ = solve_rotation(tree, RA, DEC)
        self.assertLess(angle, 0.0)
        self.assertGreater(angle, -10.0)
        self.assertEqual(counts, (1, 1, 1, 1))


if __name__ == "__main__":
    unittest.main()
