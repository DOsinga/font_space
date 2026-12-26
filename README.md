# Font Space

Two neural networks trained on 56,443 fonts draw letters in your browser. Each represents a font with 40 numbers. The editor lets you compare the models, adjust individual numbers, change features such as serifs, or blend two fonts.

The [eight-letter transformer experiment](benchmarks/encoder.md) learns to infer those 40 numbers from a few labeled characters. It compares two sets of letters from the same font, tests an adversary that tries to identify the references, and measures how well the resulting vectors reproduce unseen characters.

## Try it locally

Both trained decoders are included. All you need to build the demo is Python 3 and its standard library.

```sh
git clone https://github.com/DOsinga/font_space.git
cd font_space
python3 build_web.py
```

Open `runs/browser/font-space.html` in a browser with WebAssembly SIMD and Web Workers. To host it yourself, unzip `runs/browser/font-space-site.zip` into a static web directory. Keep `index.html` and both `.bin` files together.

## Experiments

This repository contains the font completion experiments, browser demos and a reproduction of Erik Bernhardsson’s 50,000-font experiment. The [benchmark notes](benchmarks/README.md) cover the full training runs, paired-letter loss, FiLM and tests on unfamiliar fonts. The [signed-distance experiment](benchmarks/distance.md) compares learning letter contours with sharpening the pixel model at render time.

This is an independent Git repository inside `djangosite/projects/font_space`. Django discovers `font_space.html` and serves the project at `/projects/font_space`. Its assets in `static/` include both decoders and the named font catalogs. The site needs no PyTorch installation or training data. The training scripts and standalone exports also work outside Django.

Keep training output in `runs/`. The checkpoints, datasets and standalone bundles stay local. Run `python -m unittest` in the project environment to check the training split and model initialization without downloading any fonts.

## Font Space in the browser

Edit the shared project content in `font_space.html` and the JavaScript and CSS in `static/`. Django supplies the normal douwe.com page layout. The offline and static builds wrap the same content in `web/standalone.html`. Each decoder uses 7.51 MB of weights. The hosted demo fetches each model on first use. The single-file version embeds both.

**Fitted** starts with a vector optimized for each named face using all 62 glyphs. **Transformer** uses the encoder and decoder trained jointly for 16 rounds. The encoder computed the catalog vectors in advance from `AHOagns2`. Both decoders draw all 62 characters. The catalog favors Fitted because it retained faces that Fitted reproduced well. See the [eight-example benchmark](benchmarks/encoder.md) for a comparison with equal inputs.

Switching models keeps the selected face, features, blend endpoints and percentage. Each model gets its own slider edits because the two coordinate systems are independent.

Type up to 32 letters, digits or spaces. The model draws bitmaps and estimates spacing from their ink bounds. It can leave gaps in thin strokes.

- **Edit font** starts with a searchable collection of 165 faces. Each of the 40 sliders controls one coordinate. The gray marks show the starting positions. Bold, Italic and Serifs change multiple coordinates while keeping your manual adjustments. Reset returns to the starting font.
- **Blend fonts** interpolates between two sets of coordinates, initially the current edit and Arial Black. Choose **Edit this blend** to keep the result as the starting point for further edits.

Copy the page address to share the displayed font. Fitted keeps the original 80-character fragment. Transformer adds `t-` after `#`. Each coordinate uses two base-62 characters, with steps of 0.001 within the usual slider range (±1.25) and 0.005 beyond it. A shared blend opens in the editor. The link only stores the displayed vector. Switching models after opening a custom link uses the closest named font in the other model.

For debugging, add `?debug=1` before the `#` in the URL to show Save PNG below the character set. It exports the words on the selected background at 2400 × 1000 pixels.

Each output channel has its own scale for 8-bit storage. A worker expands the weights to floats and evaluates the decoder using WebAssembly SIMD. It prioritizes the preview over the rest of the alphabet. The renderer interpolates the 64 × 64 predictions and uses the local slope to sharpen outlines. No text is sent to a server.

### Rebuild the named font catalog

Bernhardsson’s dataset contains glyph images without font names. Each model has its own catalog for the same set of named fonts. The browser receives names, style vectors and feature directions. No original font files are included.

The catalogs were built from fonts installed on macOS and the Google Fonts archive used in the experiments. Rebuild Fitted first. Transformer uses the same list of names.

```sh
python export_catalog.py --archive /path/to/google-fonts.zip
python export_catalog.py --checkpoint runs/encoder40/joint/model.pt --archive /path/to/google-fonts.zip --device cpu
python build_web.py
```

The script searches `/System/Library/Fonts` by default. Use `--font-dir` to point to a different copy of the fonts. Omit `--archive` for the smaller local collection. The script keeps faces with a mean overlap of at least 0.68 across 62 ink masks. This is a fit to known images, not a held-out score.

The editor uses matching bold and italic faces where available and otherwise estimates the change from pairs of fonts. The serif direction was calibrated from 14 regular and 11 italic serif and sans-serif pairs. It also affects width.

### Export a new browser model

Use the [paired checkpoint](benchmarks/README.md) and [joint transformer checkpoint](benchmarks/encoder.md#reproduce) with the project environment active. Put LLVM Clang with the WebAssembly target and `wasm-ld` on your path. From the repository root run

```sh
mkdir -p runs
clang --target=wasm32 -msimd128 -ffast-math -O3 -nostdlib \
  -Wl,--no-entry,--export=weights,--export=style,--export=predict,--export=features,--strip-all \
  web/decoder.c -o runs/decoder.wasm
python export_web.py
python -m http.server 8080 --bind 127.0.0.1 --directory runs/browser
```

Add `--project` to `python export_web.py` to refresh `static/model.js` and the matching weights for Django. Visit [the local page](http://127.0.0.1:8080/) to try the separate static version. The offline file also works without the server. All editions require a browser with WebAssembly SIMD and Web Workers.

With Google Chrome and the optional Python package `playwright` installed, run `python -m unittest -v test_web` after exporting. Across all 62 characters in eight named faces, the browser output and PyTorch averaged 99.32% ink-mask overlap for Fitted and 99.69% for Transformer. This measures the fidelity of the export. For overlap with the original fonts, see the [held-out tests](benchmarks/README.md).

## Eight-reference model

Give the model eight labeled glyph images from a font and the identity of a missing character. It draws that character at 64×64. Every training example picks eight random references and one disjoint target from the same face. At inference, the same references can fill the rest of the alphabet.

The reference encoder keeps a grid of features for each glyph. Cross-attention lets the target decoder combine these features across the eight references. Both models receive a neutral template averaged from the training faces for the requested letter. The flow model starts with a noisy version of that template and integrates a conditional velocity field. The direct baseline uses the same architecture and predicts pixels in one pass. Both automatically use Metal on a Mac with PyTorch MPS.

## Run locally

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
curl -fL https://codeload.github.com/google/fonts/zip/f8656d9819bfc7754f09a597410c58825a5efcfc -o google-fonts.zip
.venv/bin/python prepare.py google-fonts.zip runs/glyphs.pt --families 800
.venv/bin/python train.py runs/glyphs.pt runs/flow --kind flow --steps 12000
.venv/bin/python train.py runs/glyphs.pt runs/direct --kind direct --steps 12000
```

The preparer reads the [Google Fonts archive](https://github.com/google/fonts) in place, using the OFL directory and keeping only faces with the 62 supported characters. The archive includes the licenses for the original fonts. Pass `--families 0` to rasterize every eligible family. The 10% held-out split is by family directory, including every weight of the family in the same split.

Each run saves a checkpoint and a comparison sheet with eight references, the generated target and the real target from a held-out family. Use the same command with `--resume` and a higher `--steps` to continue a run. At evaluation both models get the same 128 held-out tasks. Foreground intersection over union measures overlap with the actual glyph and can penalize a plausible alternate drawing.

```sh
.venv/bin/python complete.py runs/flow/model.pt runs/completed.png \
  --font /path/to/latin.ttf --known AHOgnops
```

To supply your own samples, use eight `--reference CHAR=path.png` arguments with aligned dark glyphs on a white background. Use `--targets` to choose a subset of missing characters and `--seed` to try another flow sample. Results are bitmap sheets. An installable font would also need outlines, spacing and font metadata.

## MacBook pilot

The 800-family draw yielded 1,833 usable faces in 762 families. Both models trained on 1,680 faces. On 128 completion tasks drawn from the 153 held-out faces, the direct model reached 0.674 foreground IoU and the flow model reached 0.468. Feeding the direct model the same reference characters in the wrong font lowered IoU to 0.424. The 12,000-step training runs took about 56 seconds for the direct model and 73 seconds for the flow model on an M5 Max, after rasterization.

The direct model produces more legible glyphs at this training budget. It still rounds off details and sometimes borrows features from the neutral template.

## Explore a learned font space

The embedding experiment learns one 40-number vector for each face. A small decoder takes that vector and the requested character and draws its bitmap. It reserves eight glyphs per face for reconstruction testing. The axes for weight, width and slant are fitted to measured glyph traits in the learned space. The explorer decodes each slider position locally with an 8-bit copy of the decoder.

```sh
.venv/bin/python embed.py runs/glyphs.pt runs/embedding/model.pt
.venv/bin/python export_explorer.py runs/embedding/model.pt runs/glyphs.pt /path/to/visualization/font-space.html
```

On the M5 Max, 18,000 training steps on 1,833 faces took about 11 seconds, excluding glyph preparation. Foreground IoU was 0.706 across 14,664 held-out glyphs from those same faces. This is a smaller reproduction of [Bernhardsson's experiment](https://erikbern.com/2016/01/21/analyzing-50k-fonts-using-deep-neural-networks.html).

For the full experiment, download the original `fonts.hdf5` from Bernhardsson's post and pass it directly to both scripts. The HDF5 already stores the same character order and ink polarity as this project. The training set uses 54 glyphs per face, cycling through every one before reshuffling for the next epoch.

```sh
.venv/bin/python embed.py /path/to/fonts.hdf5 runs/full-embedding/model.pt --epochs 12 --batch 512
.venv/bin/python export_explorer.py runs/full-embedding/model.pt /path/to/fonts.hdf5 /path/to/visualization/font-space-full.html
```

For the contour comparison, use `--edge-weight .6` with a separate checkpoint. This gives 60% of the pixel loss to locations where target intensity varies in a 3×3 neighborhood, while retaining the same pixel overlap loss and data split.

```sh
.venv/bin/python embed.py /path/to/fonts.hdf5 runs/full-edge-embedding/model.pt --epochs 12 --batch 512 --edge-weight .6
.venv/bin/python compare_q.py /path/to/fonts.hdf5 runs/full-embedding/model.pt runs/full-edge-embedding/model.pt
```

The Q comparison measures outline agreement within one pixel and isolates likely tail ink by using the lower part of the glyph outside a dilated O from the same face.

On the full 56,443-face dataset, the baseline and boundary-weighted runs each used 12 epochs. Training took 118 and 150 seconds respectively on the M5 Max, after loading the dataset. On 7,249 held-out Qs, weighting the boundary increased tail-region IoU from 0.148 to 0.177 and tail ink recall from 0.181 to 0.244. IoU across all 451,544 held-out glyphs changed from 0.563 to 0.558. The full slider preview uses the boundary-weighted checkpoint.

## Spatial slider demo

The compact convolutional decoder uses the style vectors from the full embedding run. After training it, open `runs/spatial-fonts.html` in a browser. The HTML includes the decoder weights and runs offline.

```sh
.venv/bin/python train_compact.py --train --data /path/to/fonts.hdf5
.venv/bin/python export_compact.py runs/compact/control.pt /path/to/fonts.hdf5 runs/spatial-fonts.html
```

## Full-size comparison and nearest neighbors

The [benchmark instructions](benchmarks/README.md) describe the data cache and the full-size spatial model. To repeat the original network training and compare it with both the published weights and the full-size spatial checkpoint, run these commands with the project environment active.

```sh
cache="$HOME/Library/Caches/font-completion"
python train_original.py "$cache/bernhardsson-fonts.hdf5" runs/bernhardsson
python compare_original.py runs/bernhardsson/model.pt runs/comparison --matched runs/spatial-matched/model.pt
```

To see how much near-duplicate fonts help with held-out letters, run `python neighbors.py` followed by `python neighbor_examples.py`. These use the full-size spatial checkpoint and write scores and examples to `runs/neighbors/`.
