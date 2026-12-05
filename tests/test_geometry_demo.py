import unittest

import numpy as np
from examples.geometry_demo import geometry_panels, make_preview


class GeometryDemoTests(unittest.TestCase):
    def test_affine_changes_synthetic_image(self):
        source, transformed = geometry_panels()
        self.assertEqual(source.shape, (300, 360, 3))
        self.assertEqual(transformed.shape, source.shape)
        self.assertFalse(np.array_equal(source, transformed))
        self.assertEqual(make_preview().shape, (435, 780, 3))
