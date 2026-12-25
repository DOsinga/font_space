# Paired letters and FiLM

All four runs start from the same spatial decoder and 40-dimensional font embeddings after 12 epochs. The control gets three more epochs, just like the other runs. All four use the same examples, order, noise seeds, and learning-rate schedule. The four checkpoints are separate from the slider demo.

## Results on this Mac

The four fine-tunes took 15 minutes 57 seconds in total, including the end-of-epoch evaluations. All overlap scores below are percentages. The final two columns use the tail region on the original test split.

| Model | All letters | No close match | External fonts | Q-tail IoU | Tail misses |
|---|---:|---:|---:|---:|---:|
| Bernhardsson’s published weights | 58.23 | 48.95 | 31.81 | 17.58 | 2,855 |
| Spatial decoder after 12 epochs | 64.21 | 56.52 | 33.86 | 29.88 | 1,152 |
| Extra training only | 64.58 | 56.72 | 33.61 | 31.61 | 1,070 |
| Paired loss | 64.55 | 56.70 | 33.71 | 35.94 | 545 |
| FiLM | 64.61 | 56.75 | 33.78 | 31.61 | 1,063 |
| Both | 64.58 | 56.72 | 33.96 | 35.95 | 555 |

The paired loss recovered some tail ink in 527 Qs the control missed and lost all overlap in two. On the 1,021 Qs with very little ink in the tail region, false tails increased from 183 to 302. Whole-Q overlap barely changed, from 62.32% to 62.31%.

Giving the control the same total ink in the tail region as the paired model raised its tail IoU from 31.61% to 34.80%. That leaves a 1.14 percentage point advantage for the paired model. Excluding close matches shrank that remaining advantage to 0.44 points.

FiLM gained 0.03 points over extra training alone on the full test. The combined model led on external fonts by 0.10 points over the starting checkpoint and beat it on 23 of 49 faces. These runs give little evidence for a general improvement on unfamiliar fonts.

## Reproduce the comparison

Run these commands from the font-completion project with its Python environment active. The cache holds Bernhardsson’s HDF5 dataset and published weights, the Google Fonts archive and the 800-family draw described in the project README. The similarity screen requires a C++20 compiler and NumPy 2.

```sh
cache="$HOME/Library/Caches/font-completion"
data="$cache/bernhardsson-fonts.hdf5"
run=runs/paired-film
bench="$run/benchmarks"

python train_spatial.py "$data" runs/spatial-matched
python benchmarks/unique.py --data "$data" --out "$bench/unique"
python benchmarks/unseen.py --cache "$cache" --output "$bench/unseen"
(cd "$bench/unseen" && python ../../../../benchmarks/validate.py)
python -m unittest test_paired
python paired.py "$data" "$run"
python score_paired.py "$run" "$bench" --device cpu --original "$cache/erikbern-model.pickle.gz"
python score_tails.py "$run" "$bench"
```

Skip the training commands for existing checkpoints. Add `--resume` to an interrupted training command to continue from the last completed epoch. Omit `--original` and its path to compare just the spatial models. Results go in `$bench/results`.

## What changed

- Each batch includes 29 pairs of letters from the same face. A pair is eligible only when both letters are in the training split. The two letters get the same noise on the style vector. Remaining letters fill the rest of the batch. All 3,149,519 training glyphs occur exactly once per epoch.
- The paired loss asks the model to reproduce the **signed difference** in ink between O and Q, P and R, F and E, or C and G. The squared error is divided by the summed squared intensity of both difference images plus 16. The mean adds to the ordinary binary cross-entropy and Dice loss with weight 0.05.
- FiLM uses the font vector to scale and shift feature channels at 8, 16 and 32 pixels before activation. Its 13,120 new parameters start at zero, making the initial decoder identical to the control.

## What the tests measure

1. **Held-out letters.** The original split hides 349,947 of 3,499,466 glyphs. Each font can contribute other letters during training. IoU is the mean overlap of the predicted and real ink masks above 50% coverage, counting an empty union as zero.
2. **No close visual match.** Keep faces where no other font reaches 80% mean glyph IoU on letters present in both training sets. The screen considers all 1,592,877,903 pairs with a safe area bound. The subset contains 184,390 test letters from a pool of 29,773 faces. The model still learns each face from its training letters.
3. **External fonts.** Screen 762 Google Fonts families against all 56,443 source faces using just `AHOPFTagnos2`. Exclude visually similar designs, related series, symbols and unstable renderings. Each of 49 retained families contributes one face. Freeze the decoder and fit a fresh style vector from those 12 letters for 120 Adam steps. Score the other 50 letters, for 2,450 predictions. The model gets pre-aligned references using font-wide scale and vertical extent. These fonts lean heavily toward script and display designs. The visual screens cannot guarantee unrelated family histories.

For the Q-tail diagnostic, count ink near the bottom of Q outside a two-pixel expansion of the real O. The O is used to score predictions, even when it was withheld from the model. An eligible Q has at least eight pixels there and an O with at least 25 pixels. A complete miss has no overlap there. A false tail means the prediction has at least eight pixels in the region while the target has fewer. Both are proxies, particularly for decorative fonts.

The equal-ink check ranks all pixels across eligible tail regions. For each model it keeps as many as the paired model predicted at 50% and recomputes pooled tail IoU. This diagnostic separates stronger confidence from more accurate placement. The paired intervals in `metrics.json` account for multiple letters from the same face. They describe variation over faces for one training run per variant and omit variation across seeds.

## Wider font embeddings

We expanded the 40 numbers per font to 128 and 256 after the first 12 epochs. The extra coordinates started at zero, with random weights connecting them to the decoder. That preserved the initial drawings and let the new coordinates learn. All three models then got the same three epochs of paired training. Each width ran once.

| Numbers per font | Held-out letters | No close match | External, 12 references | External, 50 held out | Q-tail IoU | Tail misses |
|---:|---:|---:|---:|---:|---:|---:|
| 40 | 64.55% | 56.70% | 45.87% | 33.71% | 35.94% | 545 |
| 128 | 64.60% | 56.76% | 50.56% | 32.76% | 35.96% | 556 |
| 256 | 64.64% | 56.82% | 53.49% | 32.35% | 36.04% | 559 |

With more numbers the model reproduced the 12 reference letters better but did worse on the other 50. This suggests overfitting when we fit a new font with the same 120 Adam steps. At 256 dimensions the loss on withheld letters was 1.36 percentage points, with an approximate 95% interval of 0.77 to 1.95 points across families. The 256-dimensional model beat the 40-dimensional one on 13 of 49 families.

On a fixed sample of 32,768 held-out letters from familiar fonts, setting the extra coordinates to zero after training reduced overlap by 0.06 points for 128 and 0.12 for 256. The two new runs took 4 minutes 8 seconds and 5 minutes 7 seconds on the Mac, including validation. These results cover widening a trained model. Training at each width from scratch could give different results.

To repeat the experiment, first run the paired comparison above. The scorer reuses its 40-dimensional checkpoint and test split. It fits fresh vectors for all three models on the same 12 letters per external font, with the decoder frozen.

```sh
data="$HOME/Library/Caches/font-completion/bernhardsson-fonts.hdf5"
python paired.py "$data" runs/width/128 --variants pairs --dimensions 128
python paired.py "$data" runs/width/256 --variants pairs --dimensions 256
python score_width.py runs/width --device mps
```

Use `--device cpu` without Metal. The summary, per-letter scores and sample sheet go in `runs/width/results/`.
