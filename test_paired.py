import unittest

import numpy as np
import torch

from paired import GlyphDecoder, PAIRS, batches, difference_loss, split_data, widen
from prepare import CHARS
from train_spatial import decoder


class PairedTrainingTest(unittest.TestCase):
    def test_expanding_styles_preserves_all_letters_and_learns_new_dimensions(self):
        torch.manual_seed(29)
        base = decoder()
        styles = torch.randn(62, 40)
        source = {"decoder": base.state_dict(), "styles": styles}
        letters = torch.eye(62)
        expected = base(torch.cat([styles, letters], 1))
        for width in (128, 256):
            expanded = widen(source, width)
            style = expanded["styles"].requires_grad_()
            net = GlyphDecoder(expanded)
            output = net(torch.cat([style, letters], 1))
            torch.testing.assert_close(output, expected)
            output.square().mean().backward()
            self.assertTrue((style.grad[:, 40:].abs().sum(0) > 0).all())

    def test_paired_batches_keep_the_original_holdout(self):
        faces = 56443
        pairs, singles, test = split_data(faces)
        original = np.random.RandomState(0).permutation(faces * 62)
        np.testing.assert_array_equal(test.numpy(), original[:349947])
        plan, n = batches(pairs, singles, 901)
        ids = torch.cat(plan).numpy()
        np.testing.assert_array_equal(np.sort(ids), np.sort(original[349947:]))
        left, right = np.stack([batch[:2*n].numpy().reshape(2, n) for batch in plan], axis=1)
        np.testing.assert_array_equal(left // 62, right // 62)
        alphabet = np.array(list(CHARS))
        self.assertEqual(set(np.char.add(alphabet[left % 62], alphabet[right % 62]).ravel()), set(PAIRS))

    def test_film_starts_at_the_checkpoint_and_learns_from_paired_letters(self):
        torch.manual_seed(29)
        base = decoder()
        model = GlyphDecoder({"decoder": base.state_dict()}, film=True)
        style = torch.randn(4, 40).repeat(2, 1)
        letters = [CHARS.index(c) for c in "OPFCQREG"]
        x = torch.cat([style, torch.eye(62)[letters]], 1)
        logits = model(x)
        torch.testing.assert_close(logits, base(x), rtol=0, atol=0)
        targets = torch.zeros_like(logits)
        targets[4:, -24:] = 1
        loss = difference_loss(logits.sigmoid(), targets, 4)
        loss.backward()
        self.assertGreater(model.film.weight.grad.norm().item(), 0)
        optimizer = torch.optim.Adam(model.film.parameters(), lr=.001)
        optimizer.step()
        self.assertLess(difference_loss(model(x).sigmoid(), targets, 4).item(), loss.item())
        restored = GlyphDecoder({"decoder": base.state_dict(), "film": model.film.state_dict()})
        torch.testing.assert_close(restored(x), model(x))


if __name__ == "__main__":
    unittest.main()
