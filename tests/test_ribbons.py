import unittest

import numpy as np

from stillloom_video.ribbons import draw_ribbon


class RibbonTest(unittest.TestCase):
    def test_uv_endpoints_shading_and_internal_seams(self):
        image = np.full((50, 100, 3), 9, np.uint8)
        texture = np.zeros((11, 51, 3), np.uint8)
        texture[:, :, 0] = np.arange(51) * 4
        texture[:, :, 1] = np.arange(11)[:, None] * 20
        texture[:, :, 2] = 120
        top = np.float32([[10, 10], [35, 10], [60, 10]])
        draw_ribbon(image, texture, top, top + [0, 10], shade=[1, 0.5, 1])
        for x in range(11, 60):
            weight = 0.5 + abs(x - 35) / 50
            np.testing.assert_allclose(
                image[15, x],
                [(x - 10) * 4 * weight, 100 * weight, 120 * weight],
                atol=2,
            )
        np.testing.assert_array_equal(image[1], 9)
        self.assertEqual(texture[5, 25].tolist(), [100, 100, 120])

    def test_twists_clipping_single_pixel_and_noncontiguous_canvas(self):
        image = np.zeros((32, 64, 3), np.uint8)
        view = image[:, ::2]
        tex = np.full((1, 1, 3), 200, np.uint8)
        top = [[-4, 0], [22, 23], [60, 20]]
        lower = [[-4, 22], [22, 0], [60, 20]]
        draw_ribbon(view, tex, top, lower)
        self.assertGreater(np.count_nonzero(view[:, :, 0]), 100)
        self.assertTrue(np.all(image[:, 1::2] == 0))
        self.assertTrue(np.any((view > 0) & (view < 200)))
        self.assertTrue(np.all(view[30:] == 0))
        before = image.copy()
        draw_ribbon(view, tex, [[999, 0], [900, 10]], [[999, 19], [900, 29]])
        draw_ribbon(view, tex, top, top)
        np.testing.assert_array_equal(image, before)

    def test_invalid_input_leaves_destination_untouched(self):
        image = np.zeros((8, 8, 3), np.uint8)
        top = [[0, 0], [8, 0]]
        for bad in ([np.nan, 1], [-1, 1], [1], [1, 3]):
            with self.assertRaises(ValueError):
                draw_ribbon(image, image, top, [[0, 8], [8, 8]], shade=bad)
        with self.assertRaises(ValueError):
            draw_ribbon(image, image, [[np.inf, 0], [1, 1]], top)
        self.assertFalse(image.any())
