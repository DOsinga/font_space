"""Fit the browser's named faces or encode them from eight reference glyphs."""
import argparse
import io
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
import torch
from fontTools.ttLib import TTFont

from benchmarks.unseen import CHARS, render
from compare_original import load
from encoder import FontEncoder
from paired import GlyphDecoder
from score_encoder import REFS, encode, references
from score_paired import fit_styles
from train import select_device


LOCAL = (
    "Times New Roman", "Arial", "Georgia", "Verdana", "Courier New", "Trebuchet MS",
    "Arial Narrow", "Comic Sans MS", "Tahoma", "Andale Mono", "Arial Black", "Arial Rounded Bold",
    "Impact", "Brush Script", "DIN Alternate Bold", "DIN Condensed Bold", "Trattatello", "Microsoft Sans Serif",
)
COLLECTIONS = (
    "Baskerville", "Futura", "Didot", "GillSans", "Charter", "Copperplate", "Palatino", "Optima",
    "Helvetica", "HelveticaNeue", "AmericanTypewriter", "Avenir", "Menlo", "Rockwell", "Papyrus",
    "Monaco", "Hoefler Text",
)
PAIRS = (
    ("Alegreya", "Alegreya Sans"), ("Ancizar Serif", "Ancizar Sans"), ("Average", "Average Sans"),
    ("Averia Serif Libre", "Averia Sans Libre"), ("Hedvig Letters Serif", "Hedvig Letters Sans"),
    ("IBM Plex Serif", "IBM Plex Sans"), ("Inria Serif", "Inria Sans"), ("Libertinus Serif", "Libertinus Sans"),
    ("Merriweather", "Merriweather Sans"), ("Noto Serif", "Noto Sans"), ("PT Serif", "PT Sans"),
    ("Quattrocento", "Quattrocento Sans"), ("Roboto Serif", "Roboto"), ("Source Serif 4", "Source Sans 3"),
)
GOOGLE = [name for pair in PAIRS for name in pair] + [
    "Roboto Mono", "Lora", "Montserrat", "Open Sans", "Indie Flower", "Bebas Neue", "Lobster", "Rubik",
    "Inter", "Carlito", "Arimo", "Playfair Display", "Lato", "Nunito", "Oswald", "Caveat", "Raleway",
    "Pacifico", "Anton", "Comfortaa", "Bitter", "Space Grotesk", "Space Mono", "Orbitron", "DM Serif Display",
    "Bangers", "Barlow", "EB Garamond", "Inconsolata", "Work Sans", "Archivo Black", "Montserrat Alternates",
    "Outfit", "Urbanist", "Cormorant Garamond", "Manrope", "Domine", "Special Elite", "Crimson Text",
    "Libre Baskerville", "Libre Franklin",
]
SERIFS = {serif for serif, _ in PAIRS} | {
    "Times New Roman", "Georgia", "Courier New", "Baskerville", "Didot", "Charter Roman", "Copperplate",
    "Palatino", "American Typewriter", "Rockwell", "Hoefler Text", "Lora", "Playfair Display", "Bitter",
    "DM Serif Display", "EB Garamond", "Cormorant Garamond", "Domine", "Crimson Text", "Libre Baskerville",
}


def local_faces(folder):
    files = {path.name: path for path in folder.rglob("*") if path.suffix in (".ttf", ".ttc")}
    for family in LOCAL:
        for suffix in ("", " Italic", " Bold", " Bold Italic"):
            path = files.get(family + suffix + ".ttf")
            if path:
                yield path.stem, render(path.read_bytes())
    for family in COLLECTIONS:
        path = files.get(family + ".ttc")
        if path:
            with TTFont(path, fontNumber=0, lazy=True) as font:
                yield font["name"].getDebugName(4), render(path.read_bytes())


def google_faces(path):
    with ZipFile(path) as archive:
        members = {}
        for file in sorted(archive.namelist()):
            parts = file.split("/")
            if len(parts) == 4 and parts[1] == "ofl" and file.endswith(".ttf"):
                if "[" in file or file.endswith(("-Regular.ttf", "-Italic.ttf")):
                    members.setdefault((parts[2], "-Italic" in file), file)
        for family in GOOGLE:
            for italic in (False, True):
                file = members.get((family.lower().replace(" ", ""), italic))
                if not file:
                    continue
                raw = archive.read(file)
                axes = None
                if "[" in file:
                    with TTFont(io.BytesIO(raw), lazy=True) as font:
                        axes = [max(a.minValue, min(400, a.maxValue)) if a.axisTag == "wght" else a.defaultValue
                                for a in font["fvar"].axes]
                yield family + (" Italic" if italic else ""), raw, axes


def delta(fonts, pairs):
    return [mean(fonts[b][i] - fonts[a][i] for a, b in pairs) for i in range(40)]


def serif_pairs(faces, families):
    pairs = [(a + s, b + s) for s in ("", " Italic") for a, b in families
             if a + s in faces and b + s in faces]
    if not pairs:
        raise ValueError("No matching serif and sans-serif faces for calibration")
    return pairs


def sans_direction(net, center, faces, pairs):
    refs = [CHARS.index(c) for c in "HEOMINQRGWATFaghtypnmseuoi02"]
    names = [name for pair in pairs for name in pair]
    fitted = {}
    for start in range(0, len(names), 24):
        # Adam's epsilon makes the fitted coordinates sensitive to the batch size.
        stop = min(start + 24, len(names))
        batch = names[max(0, stop - 24):stop]
        glyphs = torch.stack([faces[n] for n in batch])[:, refs].to(center.device)
        letters = torch.eye(len(CHARS))[refs].repeat(len(batch), 1).to(center.device)
        styles = fit_styles(net, center, glyphs, letters, steps=110)
        fitted.update(zip(batch, styles.double().numpy()))
    direction = np.mean([fitted[b] - fitted[a] for a, b in pairs], axis=0)
    return (direction * .698 / np.linalg.norm(direction)).tolist()


def fit_catalog(net, center, faces):
    names = list(faces)
    alphabet = torch.eye(len(CHARS))
    fitted = {}
    for stop in range(len(names), 0, -12):
        batch = names[max(0, stop - 12):stop]
        glyphs = torch.stack([faces[n] for n in batch])
        letters = alphabet.repeat(len(batch), 1)
        styles = fit_styles(net, center, glyphs.to(center.device), letters.to(center.device), steps=155)
        inputs = torch.cat([styles.repeat_interleave(len(CHARS), 0), letters], dim=1)
        prediction = torch.cat([net(x.to(center.device)).cpu() for x in inputs.split(248)]).view_as(glyphs) > 0
        target = glyphs > 127
        iou = (prediction & target).sum((2, 3)) / (prediction | target).sum((2, 3)).clamp_min(1)
        for name, vector, score in zip(batch, styles.tolist(), iou.mean(1).tolist()):
            if score >= .68:
                fitted[name] = [round(x, 6) for x in vector]
    return {name: fitted[name] for name in names if name in fitted}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/paired-film/pairs/model.pt"))
    parser.add_argument("--font-dir", type=Path, default=Path("/System/Library/Fonts"))
    parser.add_argument("--archive", type=Path, help="Google Fonts ZIP from the training experiments")
    parser.add_argument("--output", type=Path, help="Defaults to static/catalog.js or static/transformer.js")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(5)
    device = select_device(args.device)
    checkpoint = load(args.checkpoint)
    joint = "joint_decoder" in checkpoint
    fitted_catalog = Path("static/catalog.js")
    output = args.output or (Path("static/transformer.js") if joint else fitted_catalog)
    faces = dict(local_faces(args.font_dir))
    if "Times New Roman" not in faces or "Arial Black" not in faces:
        parser.error("--font-dir must contain the initial faces Times New Roman and Arial Black")
    calibration = faces
    families = [("Times New Roman", "Arial"), ("Georgia", "Verdana")]
    if args.archive:
        calibration = {}
        families = PAIRS
        for name, raw, axes in google_faces(args.archive):
            faces[name] = render(raw, variations=axes)
            # The serif control was calibrated at the fonts' default weights, before fitting regular faces.
            if not joint:
                calibration[name] = render(raw) if axes else faces[name]

    if joint:
        catalog = json.loads(fitted_catalog.read_text().split("=", 1)[1].strip().removesuffix(";"))
        names = catalog["fonts"].keys()
        if missing := names - faces.keys():
            parser.error("Missing fonts from the fitted catalog: " + ", ".join(sorted(missing)))
        net = FontEncoder().to(device).eval()
        net.load_state_dict(checkpoint["encoder"])
        glyphs = torch.stack([faces[n] for n in names])
        vectors = encode(net, references(glyphs, REFS), device)
        fonts = {n: [round(x, 6) for x in v] for n, v in zip(names, vectors.tolist())}
        sans = delta(fonts, serif_pairs(fonts, families))
    else:
        net = GlyphDecoder(checkpoint).to(device).eval().requires_grad_(False)
        center = checkpoint["styles"].mean(0).to(device)
        sans = sans_direction(net, center, calibration, serif_pairs(calibration, families))
        fonts = fit_catalog(net, center, faces)
    serifs = [name for name in fonts if name.removesuffix(" Italic").removesuffix(" Bold") in SERIFS]
    catalog = dict(fonts=fonts, serifs=serifs, sans=sans)
    for suffix in ("Italic", "Bold"):
        catalog[suffix.lower()] = delta(fonts, [(a, f"{a} {suffix}") for a in fonts if f"{a} {suffix}" in fonts])
    variable = "transformer" if joint else "studio"
    output.write_text(f"const {variable} = " + json.dumps(catalog, separators=(",", ":"), allow_nan=False) + ";\n")
    print(f"Wrote {len(fonts)} faces to {output}")


if __name__ == "__main__":
    main()
