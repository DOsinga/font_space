# A font in eight letters

The experiment asks whether two different samples from a typeface lead to the same point in a 40-dimensional font space. It also checks the letters that point generates.

## Results on unfamiliar fonts

The joint model gave the highest average ink overlap. Given two independent samples of eight characters, it also found the matching font in 206 of 245 searches. The existing decoder with an optimized vector found 107. These are five trials on the same 49 families.

| Model | Fixed letters, ink IoU | Fixed matches / 49 | Random letters, ink IoU | Random matches / 245 |
|---|---:|---:|---:|---:|
| Bernhardsson, fitted | 30.68% | 16 | 29.70% | 83 |
| Font Space, fitted | 32.88% | 23 | 31.74% | 107 |
| Transformer with existing decoder | 33.59% | 44 | 32.61% | 191 |
| Same with adversary | 33.59% | 44 | 32.59% | 190 |
| Joint training from scratch | 34.37% | 41 | 33.83% | 206 |
| Joint with extra training | 34.30% | 41 | 33.73% | 206 |
| Joint with extra training and adversary | 34.28% | 41 | 33.73% | 204 |
| Flow refinement of transformer output | 23.40% | 44 | 22.71% | 191 |

Across randomized reference sets, the joint model beat the existing fitted decoder on 42 of 49 families. Its average advantage was 2.09 percentage points, with an approximate 95% interval of 1.42 to 2.76 points. Results depend on the metric. On the fixed letters the existing fitted decoder still had slightly lower mean absolute pixel error (0.0735 versus 0.0752) and slightly better one-pixel contour agreement (62.5% versus 62.1%). The flow model uses the same embeddings as the direct model. Its single samples did poorly at matching the exact ink.

### How much would a guess get right?

On the 2,450 fixed test glyphs, ink covers 6.98% of pixels on average. Background shared by both drawings contributes nothing to the score.

| Guess | Mean ink IoU |
|---|---:|
| Uniformly scatter each glyph’s true number of ink pixels | 3.72% |
| Use the real character from a different test font | 12.52% |
| Draw the average training image of the right character at a 50% threshold | 14.77% |
| Run the joint model with a different font’s examples | 16.91% |
| Run the joint model with the correct examples | 34.37% |

The random estimate samples the intersection 1,000 times per glyph from the hypergeometric distribution. Chance depends on the amount of ink. The Q in Major Mono Display covers 2,014 of 4,096 pixels, so even random placement averages about 33% for that Q. The wrong-font scores average all 48 alternatives per target. The correct references improved the joint model’s average score for every family.

### What the adversary changed

An independent linear classifier learned to guess the eight input characters using 10,000 faces and was tested on 4,000 other faces, all familiar to the font encoder. Chance precision is 8/62 or 12.9%. With the website decoder, the adversary reduced precision from 21.1% to 15.0%. Both encoders matched 2,982 of the 4,000 fonts across disjoint views. After joint training, the matched continuations reduced precision from 30.1% to 23.2%, with 3,317 versus 3,325 correct matches. This is evidence that the letter identities became harder to read from the vector. There was no clear gain in reconstruction.

### Previously seen fonts

On all 349,947 held-out glyphs in the original corpus, the learned Font Space table scores 64.55% and Bernhardsson’s table scores 58.23%. Both tables were optimized using about 56 letters per face. With eight random training letters, the direct encoder scores 56.00%, its adversarial version 55.99%, and the joint encoder 57.96%. Both joint continuations round to 58.23%. The difference in the number of examples matters here.

## Training

The [dataset and original split](README.md) are the same as for the website model. All 56,443 fonts contribute training examples. The 349,947 test glyphs are excluded from both the encoder inputs and the training targets.

Each training example uses 24 distinct characters from one face. Two disjoint sets of eight labeled glyphs go through the same encoder. Each of the two resulting vectors has to predict four other glyphs. In eight rounds, every one of the 3,149,519 training glyphs is a target at least once. The last few targets for each font wrap back to the start of its shuffled list.

Two strided convolutions and a linear layer turn each image into a token. The character identity is added to the token. Two transformer layers with four attention heads combine the eight tokens, without positions that would depend on input order. The mean is projected to 40 numbers. The decoder sees only those numbers and the requested character.

The reconstruction objective combines binary cross-entropy and Dice loss. A symmetric contrastive loss uses the other view of the same font as the positive and the other faces in the batch as negatives. Its temperature is 0.12 and its weight is 0.02.

- **Direct** learns through the frozen 40-dimensional decoder used by the site. No training font vector is supplied as a target. After eight rounds, the encoder trains for three more rounds at a lower learning rate.
- **Adversarial** starts at the same eight-round checkpoint and sees the same three rounds. A classifier tries to recover the eight character identities from the vector. The encoder receives the [reversed gradient](https://jmlr.org/papers/v17/15-239.html) with weight 0.15. The direct control trains the same classifier with zero gradient into the encoder.
- **Joint** trains both the encoder and a fresh decoder from scratch for 16 rounds. This is the editor’s **Transformer** option. Its coordinate system is independent of the **Fitted** decoder used by the direct and adversarial encoders.
- **Joint continuations** start from that same checkpoint and update both networks for three more rounds, with and without the adversarial gradient.
- **Flow** uses the direct encoder. A conditional U-Net learns a correction from Gaussian noise around the direct prediction to the real glyph. Training uses 384,000 targets, six or seven per font, from a separate shuffle. Sampling uses eight Euler steps and a fixed random seed. This tests one flow refinement recipe.

## Evaluation

The [49 external families](README.md#what-the-tests-measure) were screened for visual similarity to the training set. Many are unusual script and display faces. The benchmark uses aligned glyphs. The same 49 families were used in previous experiments.

For the fixed comparison, every model gets `AHOagns2`. Bernhardsson’s released decoder and the current Font Space decoder each get 120 Adam steps to fit 40 fresh values to those eight images. The encoders infer the numbers in one pass. Each model draws the 50 characters outside the 12 used in the similarity screen. The score is mean ink intersection over union at 50% coverage. In a separate retrieval test, each font in the first set is matched to its nearest centered vector by cosine similarity among the 49 fonts encoded from `DEPilrt7`.

Five further trials independently draw two disjoint sets of eight per family, then match the resulting codes. Only characters outside both sets and the similarity screen count toward random-view ink scores. We average first within each family, then across families. The uncertainty intervals use paired differences across the 49 families. They do not measure variation across training runs.

## Reproduce

Start with the paired checkpoint, screened external fonts, original weights and HDF5 cache from the [benchmark setup](README.md#reproduce-the-comparison). Run from the repository root in the project environment.

```sh
run=runs/encoder40
python train_encoder.py "$run"
python train_encoder.py "$run" --joint --rounds 16
python train_encoder.py "$run/refine" --refine-joint "$run/joint/model.pt"
python encoder_flow.py "$run/direct/model.pt" "$run/flow"
python score_encoder.py "$run/results" --device mps --draws 5 \
  --encoder direct="$run/direct/model.pt" --encoder adv="$run/adv/model.pt" \
  --encoder joint="$run/joint/model.pt" --flow flow=direct:"$run/flow/model.pt" \
  --encoder control="$run/refine/control/model.pt" --encoder adversarial="$run/refine/adversarial/model.pt"
python probe_encoder.py "$run/results" --device mps \
  --encoder direct="$run/direct/model.pt" --encoder adv="$run/adv/model.pt" \
  --encoder joint="$run/joint/model.pt" --encoder control="$run/refine/control/model.pt" \
  --encoder adversarial="$run/refine/adversarial/model.pt"
python encode_fonts.py --score "$run/direct/model.pt" "$run/adv/model.pt" "$run/joint/model.pt" \
  "$run/refine/control/model.pt" "$run/refine/adversarial/model.pt"
python encoder_examples.py "$run/results/predictions.pt"
python score_chance.py "$run/results/predictions.pt"
python -m unittest test_encoder
```

Use `--device cpu` without Metal. Training supports `--resume`. Each `embeddings.pt` contains the matrix `styles` in original dataset order, eight input character indices per row in `ids`, and, with `--score`, per-glyph overlap in the order of the test mask. Open `results/overlap.html` in a recent browser to inspect every prediction offline. The results directory also holds `metrics.json`, `probe.json`, `chance.json`, `predictions.pt`, `comparison.png` and `blends.png`.
