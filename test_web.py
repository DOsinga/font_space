"""Run the exported page offline in Chrome and compare it with the training checkpoint."""
import base64
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch

from compare_original import load
from export_web import FACES
from paired import GlyphDecoder
from prepare import CHARS


PAGE = Path("runs/browser/font-space.html")
CHECKPOINT = Path("runs/paired-film/pairs/model.pt")


@unittest.skipUnless(PAGE.exists() and CHECKPOINT.exists() and importlib.util.find_spec("playwright"),
                     "Build the browser demo and install Playwright to run the Chrome comparison")
class BrowserTest(unittest.TestCase):
    def test_explanation_is_inline_and_png_export_is_debug_only(self):
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome")
            page = browser.new_page(offline=True)
            url = PAGE.resolve().as_uri()
            page.goto(url)
            page.wait_for_selector("#letters[aria-busy=false]")
            self.assertTrue(page.get_by_role("heading", name="How it works").is_visible())
            self.assertFalse(page.get_by_role("button", name="Save PNG").is_visible())

            page.goto(url + "?debug=1")
            page.get_by_label("Preview text").fill("OQ")
            with page.expect_download() as download:
                page.get_by_role("button", name="Save PNG").click()
            self.assertEqual(download.value.suggested_filename, "font-space-OQ.png")
            self.assertTrue(download.value.path().read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            browser.close()

    def test_offline_masks_match_pytorch(self):
        from playwright.sync_api import sync_playwright

        checkpoint = load(CHECKPOINT)
        net = GlyphDecoder(checkpoint).eval()
        styles = checkpoint["styles"][list(FACES.values())]
        x = torch.cat([styles.repeat_interleave(len(CHARS), dim=0),
                       torch.eye(len(CHARS)).repeat(len(FACES), 1)], dim=1)
        with torch.inference_mode():
            expected = net(x).numpy() > 0

        masks = []
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome")
            page = browser.new_page(offline=True)
            page.goto(PAGE.resolve().as_uri())
            for name in FACES:
                page.get_by_role("button", name=name, exact=True).click()
                page.wait_for_selector("#letters[aria-busy=false]", timeout=10000)
                packed = page.evaluate("""chars => {
                    let bytes = "";
                    for (const c of chars) {
                        const field = face.glyphs.get(c).field;
                        for (let i = 0; i < field.length; i += 8) {
                            let bits = 0;
                            for (let j = 0; j < 8; j++) bits = bits * 2 + (field[i+j] > 0);
                            bytes += String.fromCharCode(bits);
                        }
                    }
                    return btoa(bytes);
                }""", CHARS)
                masks.append(base64.b64decode(packed))
            browser.close()

        actual = np.unpackbits(np.frombuffer(b"".join(masks), dtype="u1")).reshape(expected.shape)
        iou = (actual & expected).sum(1) / (actual | expected).sum(1).clip(min=1)
        self.assertGreater(iou.mean(), .99)
        self.assertGreater(iou.min(), .9)
        print(f"Chrome vs PyTorch on {len(iou)} glyphs · mean {iou.mean():.3%} · lowest {iou.min():.3%}")
