# Learning the outline of a letter

## Results on the Mac

The clearest improvement came from rendering the existing paired model’s predictions as contours. Across 2,450 withheld letters at 256px, mean absolute pixel error fell from 0.0780 to 0.0719, with lower error in all 49 external families. Ink overlap stayed within 0.01 percentage points of ordinary resizing. Among pixels with at least 10% ink, the fraction with 10–90% ink fell from 82.54% to 8.20%.

| Model | All letters, 64px | No close match, 64px | External, 256px | Q-tail IoU, 64px | Missed tails |
|---|---:|---:|---:|---:|---:|
| Pixels | 64.58% | 56.72% | 33.12% | 31.61% | 1,070 |
| Distance only | 61.20% | 52.39% | 33.24% | 28.14% | 1,627 |
| Pixels with paired loss | 64.55% | 56.70% | 33.24% | 35.94% | 545 |
| Hybrid | 64.28% | 56.45% | 33.38% | 35.64% | 603 |

The first three score columns are mean ink IoU. All four models use the same sharp renderer at 256px. The external test favors unusual script and display faces, with 12 references per face. The hybrid gained 0.13 percentage points over paired training there, with an approximate 95% interval of −0.15 to +0.42 points over families. Each training variant ran once.

On the separate contour calibration split, moving the learned distance boundary outward by a quarter pixel raised overlap from 61.15% to 62.94%. The calibrated pixel model reached 64.65% on those same letters.

Building the targets took 6.7 seconds. Three additional epochs including validation took 3 minutes 51 seconds for distance only and 4 minutes 59 seconds for the hybrid. Some CPU scoring ran concurrently.

## How to reproduce it

Start with the 12-epoch spatial model, the control and paired checkpoints, and the scored test sets in the [benchmark instructions](README.md). Run from the repository root in the project environment. Building the targets requires a C++17 compiler and enough memory for both the original and the distance images, about 27 GiB together.

```sh
cache="$HOME/Library/Caches/font-completion"
run=runs/sdf
python paired.py "$cache/bernhardsson-fonts.hdf5" "$run" --variants sdf sdf-pairs
python benchmarks/highres.py runs/paired-film/benchmarks/unseen/unseen.pt "$cache/google-fonts.zip" "$run/highres"
python score_distance.py "$run"
python calibrate_distance.py "$run"
python export_distance.py "$run"
```

The scores, examples and interactive comparison are in `runs/sdf/results/`. The comparison uses nine selected held-out letters from faces with no close match and three external examples. The first nine reference images stay at their native 64 pixels. The three Google Fonts references were rendered at 256 pixels from the outlines. Select paired training to compare the paired model with and without distance supervision.

## Training

Both models start from the same spatial checkpoint and get three more epochs. The batches, noise, optimizer and learning-rate schedule match the earlier control and paired-letter runs. The decoder still predicts 64 × 64 values.

For each glyph, marching squares traces the 50% ink contour using linear interpolation between pixel centers. We measure the Euclidean distance from each center to the closest line segment, using positive values inside the ink and negative values outside. Values are capped at four pixels and quantized to one byte. Empty space surrounds the image. Each target depends only on its own bitmap. Only the training indices reach the loss.

- **Distance only** interprets half the previous decoder logit as a distance in pixels. The starting slope near an edge was about two logits per pixel. Smooth L1 regression with a half-pixel transition gives more weight to points near the edge. For targets at the cap, predictions on the same side beyond the cap incur no penalty.
- **Hybrid** keeps the paired model’s binary cross-entropy, Dice and letter-difference losses, and adds half the distance loss.

## Rendering and scoring

The 64px tests compare the sign of each prediction with the 50% ink mask. The Q-tail check uses the same lower region outside a dilated O as the previous experiments. The 49 external faces use the same 12 references to fit each frozen model’s style vector with the same optimizer and pixel objective, withholding all 50 remaining letters.

The enlarged test uses 2,450 reference glyphs rendered from the Google Fonts outlines at 1,024 pixels per em and reduced to a 256px canvas. Rendering the same fonts with the original settings first reproduced every 64px bitmap byte for byte. Reducing the new reference images to 64px gave 96.89% mean ink overlap with the original targets. Hairlines can appear or disappear at that scale.

For soft resizing, bilinearly interpolate the pixel probabilities. For sharp rendering, bilinearly interpolate the raw output, then divide by the local gradient magnitude to make the transition from white to ink about one output pixel wide. All models get this same treatment. The renderer can sharpen an existing edge but cannot recover detail that is absent from the 64px prediction.

As a separate diagnostic, select a global contour level for each model by maximizing mean IoU on 34,848 withheld letters from a random 10% of faces. Evaluate the selected level on the other 315,099 withheld letters. The main scores and viewer always use the original zero contour. The intervals in the score file describe variation across faces within a single run per model.
