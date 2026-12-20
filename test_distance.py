import unittest

import numpy as np
import torch

from distance import distance_fields
from paired import distance_loss
from score_distance import render


class DistanceTest(unittest.TestCase):
    def test_subpixel_contour_holes_and_crop(self):
        images = np.zeros((4, 64, 64), np.uint8)
        images[0, :, 16:48] = 255
        images[0, :, 32:36] = 0
        images[1, :, 21:] = 255
        images[1, :, 20] = 85
        images[2] = 255
        codes = distance_fields(images)
        np.testing.assert_array_equal(codes > 127, images > 127)
        d = (codes.astype(float) - 127.5) * (8 / 255)
        np.testing.assert_allclose(d[0, 30, 11:21], np.clip(np.arange(10) - 4.5, -4, 4), atol=.016)
        np.testing.assert_allclose(d[0, 30, 31:37], [.5, -.5, -1.5, -1.5, -.5, .5], atol=.016)
        np.testing.assert_allclose(d[1, 30, 19:23], np.arange(19, 23) - 20.25, atol=.016)
        self.assertAlmostEqual(d[2, 0, 32], .5, delta=.016)
        self.assertTrue((d[3] == -4).all())

    def test_saturated_targets_still_correct_wrong_sign_predictions(self):
        codes = torch.tensor([0, 255, 0, 255], dtype=torch.uint8)
        logits = torch.tensor([-12., 12., 12., -12.], requires_grad=True)
        distance_loss(logits, codes).backward()
        self.assertEqual(logits.grad.tolist()[:2], [0, 0])
        self.assertGreater(logits.grad[2].item(), 0.)
        self.assertLess(logits.grad[3].item(), 0.)

    def test_render_preserves_subpixel_edge_at_different_scales(self):
        field = (torch.arange(64) - 25.25).expand(1, 64, 64)
        for size in (64, 128, 256):
            image = render(field, size)
            self.assertAlmostEqual(image[0, 0].sum().item(), (64 - 25.75) * size / 64)
            torch.testing.assert_close(image, render(field * 3, size))
