import unittest

import torch

from encoder import FontEncoder, character_loss, training_mask
from paired import split_data
from score_chance import other_fonts, overlap
from score_encoder import random_views
from train_encoder import batches


class FontEncoderTest(unittest.TestCase):
    def test_two_views_and_targets_never_use_the_original_holdout(self):
        mask = training_mask(1293)
        seen = torch.zeros_like(mask)
        for _, rows, ids in batches(mask, 88, 83, 8):
            self.assertTrue((ids.sort(1).values.diff(dim=1) > 0).all())
            self.assertTrue(mask[rows[:, None], ids].all())
            seen[rows[:, None], ids[:, :8]] = True
        torch.testing.assert_close(seen, mask)
        expected = split_data(len(mask))[2]
        torch.testing.assert_close(torch.where(~seen.flatten())[0], expected.sort().values)

    def test_reference_order_does_not_change_style(self):
        torch.manual_seed(297)
        model = FontEncoder().eval()
        glyphs = torch.rand(3, 8, 64, 64)
        ids = torch.randperm(62)[:24].view(3, 8)
        perm = torch.randperm(8)
        with torch.no_grad():
            style = model(glyphs, ids)
            reordered = model(glyphs[:, perm], ids[:, perm])
            different = model(glyphs.roll(1, 0), ids)
        torch.testing.assert_close(reordered, style)
        self.assertFalse(torch.allclose(different, style))

    def test_only_encoder_gets_reversed_gradient(self):
        classifier = torch.nn.Linear(40, 62)
        styles = torch.randn(4, 40, requires_grad=True)
        ids = torch.randperm(62)[:32].view(4, 8)
        loss = -classifier(styles).log_softmax(-1).gather(1, ids).mean()
        normal = torch.autograd.grad(loss, (styles, classifier.weight))
        character_loss(classifier, styles, ids, .15).backward()
        torch.testing.assert_close(styles.grad, -.15 * normal[0])
        torch.testing.assert_close(classifier.weight.grad, normal[1])

    def test_random_evaluation_excludes_both_views_and_screening_letters(self):
        glyphs = torch.arange(49 * 62).view(49, 62)
        allowed = torch.randperm(62)[:50]
        for (images, ids), target in random_views(glyphs, allowed, 5):
            self.assertTrue(torch.isin(target[1], allowed).all())
            self.assertFalse(torch.isin(glyphs[target], images).any())
            self.assertEqual(len(torch.unique(images)), 49 * 16)
            torch.testing.assert_close(images % 62, ids)

    def test_wrong_font_changes_only_the_style_and_excludes_the_source(self):
        torch.manual_seed(13)
        actual = torch.rand(5, 3, 64) < .2
        predicted = torch.rand(5, 3, 64) < .3
        scores = other_fonts(predicted, actual)
        for i in range(len(actual)):
            alternatives = predicted[torch.arange(len(actual)) != i]
            expected = overlap(alternatives, actual[i]).mean(0)
            torch.testing.assert_close(scores[i], expected)
