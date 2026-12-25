"""Run the exported page offline in Chrome and compare it with the training checkpoint."""
import base64
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from compare_original import load
from paired import GlyphDecoder
from prepare import CHARS


PAGE = Path("runs/browser/font-space.html")
CHECKPOINT = Path("runs/paired-film/pairs/model.pt")


@unittest.skipUnless(PAGE.exists() and importlib.util.find_spec("playwright"),
                     "Build the browser demo and install Playwright to run the Chrome tests")
class BrowserTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright

        catalog = Path("static/catalog.js").read_text().split("=", 1)[1].strip().removesuffix(";")
        cls.catalog = json.loads(catalog)
        cls.fonts = {name: np.array(values) for name, values in cls.catalog["fonts"].items()}
        pw = cls.enterClassContext(sync_playwright())
        cls.browser = pw.chromium.launch(channel="chrome")
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.page = self.browser.new_page(offline=True)
        self.addCleanup(self.page.close)
        self.page.goto(PAGE.resolve().as_uri())
        self.page.wait_for_selector("#letters[aria-busy=false]")

    def choose(self, label, name):
        picker = self.page.get_by_role("combobox", name=label)
        picker.fill(name)
        picker.press("Enter")

    def assert_style(self, expected, atol=1e-6):
        np.testing.assert_allclose(self.page.evaluate("face.style"), expected, atol=atol)
        sliders = self.page.locator("#dimensions input").evaluate_all("els => els.map(el => el.valueAsNumber)")
        np.testing.assert_allclose(sliders, expected, atol=.0005)

    def test_features_preserve_manual_edits_until_reset(self):
        page = self.page
        self.choose("Starting font", "geor")
        regular = self.fonts["Georgia"]
        self.assert_style(regular)
        page.get_by_role("button", name="Italic").click()
        italic = self.fonts["Georgia Italic"]
        self.assert_style(italic)
        page.get_by_role("slider", name="Dimension 40").fill("0.25")
        edit = np.zeros(40)
        edit[-1] = .25 - italic[-1]
        self.assert_style(italic + edit)
        page.get_by_role("button", name="Bold").click()
        page.get_by_role("button", name="Serifs").click()
        self.assert_style(self.fonts["Georgia Bold Italic"] + self.catalog["sans"] + edit)
        page.get_by_role("button", name="Reset").click()
        self.assert_style(regular)

    def test_blending_uses_the_edit_and_keeps_both_endpoints_after_adoption(self):
        page = self.page
        self.choose("Starting font", "Times New Roman")
        page.get_by_role("button", name="Italic").click()
        first = self.fonts["Times New Roman Italic"]
        second = self.fonts["Futura Medium"]
        page.get_by_role("tab", name="Blend fonts").click()
        self.choose("Second font", "futura")
        fraction = page.locator("#fraction")
        fraction.press("Home")
        self.assert_style(first)
        fraction.press("End")
        self.assert_style(second)
        fraction.fill("25")
        blend = .75 * first + .25 * second
        self.assert_style(blend)
        page.get_by_role("tab", name="Edit font").click()
        self.assert_style(first)
        page.get_by_role("tab", name="Blend fonts").click()
        page.get_by_role("button", name="Edit this blend").click()
        self.assert_style(blend)
        page.get_by_role("slider", name="Dimension 1", exact=True).fill("0.15")
        page.get_by_role("tab", name="Blend fonts").click()
        self.assert_style(blend)
        self.choose("First font", "Verdana")
        self.assert_style(.75 * self.fonts["Verdana"] + .25 * second)

    def test_shared_blend_opens_as_an_editable_font(self):
        page = self.page
        history = page.evaluate("history.length")
        page.get_by_role("slider", name="Dimension 1", exact=True).press("Home")
        page.get_by_role("slider", name="Dimension 40").press("End")
        page.wait_for_selector("#letters[aria-busy=false]")
        edit_url = page.url
        edit = self.fonts["Times New Roman"].copy()
        edit[0], edit[-1] = -1.25, 1.25

        page.get_by_role("tab", name="Blend fonts").click()
        page.locator("#fraction").fill("25")
        page.wait_for_selector("#letters[aria-busy=false]")
        blend_url = page.url
        self.assertRegex(blend_url, r"#[a-zA-Z0-9]{80}$")
        self.assertEqual(page.evaluate("history.length"), history)

        page.reload()
        page.wait_for_selector("#letters[aria-busy=false]")
        expected = .75 * edit + .25 * self.fonts["Arial Black"]
        self.assert_style(expected, atol=.0005)
        self.assertEqual(page.url, blend_url)
        page.get_by_role("slider", name="Dimension 40").fill("0")
        page.wait_for_function("url => location.href !== url", arg=blend_url)
        page.get_by_role("button", name="Reset").click()
        page.wait_for_selector("#letters[aria-busy=false]")
        self.assertEqual(page.url, blend_url)

        page.goto(edit_url)
        page.wait_for_function("face.style[0] === -1.25")
        self.assert_style(edit, atol=.0005)
        page.goto(edit_url[:-1] + "!")
        page.wait_for_function("base.name === 'Times New Roman'")
        self.assert_style(self.fonts["Times New Roman"])

    def test_feature_change_beyond_slider_range_survives_reload(self):
        page = self.page
        page.get_by_role("slider", name="Dimension 1", exact=True).press("Home")
        page.get_by_role("button", name="Italic").click()
        page.wait_for_selector("#letters[aria-busy=false]")
        extended = page.evaluate("face.style[0]")
        self.assertLess(extended, -1.25)
        page.reload()
        page.wait_for_selector("#letters[aria-busy=false]")
        self.assertAlmostEqual(page.evaluate("face.style[0]"), extended, delta=.0025)

    def test_explanation_is_inline_and_png_export_is_debug_only(self):
        page = self.page
        self.assertTrue(page.get_by_role("heading", name="How it works").is_visible())
        self.assertFalse(page.get_by_role("button", name="Save PNG").is_visible())

        page.goto(PAGE.resolve().as_uri() + "?debug=1")
        page.get_by_label("Preview text").fill("OQ")
        with page.expect_download() as download:
            page.get_by_role("button", name="Save PNG").click()
        self.assertEqual(download.value.suggested_filename, "font-space-OQ.png")
        self.assertTrue(download.value.path().read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    @unittest.skipUnless(CHECKPOINT.exists(), "Feature maps require the training checkpoint")
    def test_q_diagram_follows_the_font_when_previewing_other_letters(self):
        self.page.get_by_label("Preview text").fill("abc")
        self.choose("Starting font", "Arial Black")
        self.page.wait_for_selector("#letters[aria-busy=false]")
        maps = self.page.locator(".grid-map").evaluate_all("""canvases => canvases.map(c => {
            const image = c.getContext("2d").getImageData(0, 0, c.width, c.height);
            return Array.from(image.data.filter((_, i) => i % 4 === 3));
        })""")
        net = GlyphDecoder(load(CHECKPOINT)).base.eval()
        style = torch.tensor(self.fonts["Arial Black"], dtype=torch.float32)
        q = torch.eye(len(CHARS))[CHARS.index("Q")]
        with torch.inference_mode():
            a = net[:7](torch.cat([style, q])[None])
            b = net[7:10](a)
            c = net[10:13](b)
            output = net[13:](c).sigmoid()
        expected = [a[0, 6].relu(), b[0, 2].relu(), c[0, 6].relu(), output]
        for pixels, feature in zip(maps, expected, strict=True):
            self.assertGreater(np.corrcoef(pixels, feature.flatten().numpy())[0, 1], .95)

    @unittest.skipUnless(CHECKPOINT.exists(), "The mask comparison requires the training checkpoint")
    def test_offline_masks_match_pytorch(self):
        net = GlyphDecoder(load(CHECKPOINT)).eval()
        names = ["Times New Roman", "Georgia Italic", "Arial Black", "Courier New", "Futura Medium",
                 "DIN Condensed Bold", "IBM Plex Sans", "Roboto Serif"]
        styles = torch.tensor(np.stack([self.fonts[name] for name in names]), dtype=torch.float32)
        x = torch.cat([styles.repeat_interleave(len(CHARS), dim=0),
                       torch.eye(len(CHARS)).repeat(len(names), 1)], dim=1)
        with torch.inference_mode():
            expected = net(x).numpy() > 0

        masks = []
        for name in names:
            self.choose("Starting font", name)
            self.page.wait_for_selector("#letters[aria-busy=false]", timeout=10000)
            packed = self.page.evaluate("""chars => {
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

        actual = np.unpackbits(np.frombuffer(b"".join(masks), dtype="u1")).reshape(expected.shape)
        iou = (actual & expected).sum(1) / (actual | expected).sum(1).clip(min=1)
        self.assertGreater(iou.mean(), .99)
        self.assertGreater(iou.min(), .9)
        print(f"Chrome vs PyTorch on {len(iou)} glyphs · mean {iou.mean():.3%} · lowest {iou.min():.3%}")
