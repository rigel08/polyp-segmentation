# LEARN: a guided walkthrough

Read the code in the order below. Each concept is explained once, where you first meet it. For each
design choice you get the reason and what would go wrong if you changed it.

**How to study it:** open the file next to this page, read the section, then explain the file out
loud without looking. If you can't say why a line is there, you haven't finished that section.
The exercises at the end let you break things on purpose. That is how interview answers stick.

## The whole pipeline on one screen

```
image + expert mask
  -> split into train / val / test, keeping repeat views together     data.py, duplicates.py
  -> resize 256x256, augment (train only), normalise                  data.py
  -> U-Net outputs one logit per pixel                                models.py
  -> Dice + BCE loss -> gradients -> AdamW step                       losses.py, train.py
  -> keep the epoch with the best validation Dice                     train.py
  -> choose a probability threshold on validation                     evaluate.py
  -> score the test set once, with confidence intervals               evaluate.py, metrics.py
  -> pick the headline model (validation), study failures (test)      compare.py, failure.py
  -> export, time, demo                                               export_onnx.py, app.py
```

Reading order: `config` → `data` → `duplicates` → `check_data` → `models` → `losses` → `train` →
`metrics` → `predict` → `evaluate` → `compare` → `failure` → `export_onnx` → `app` → `tests`.

---

## 1. `src/config.py`: the settings everything shares

**Seeds.** A computer's "random" numbers come from a generator; the same seed gives the same
sequence. We seed Python, NumPy and PyTorch, and give the data shuffler and the augmentations their
own seeds. *Without seeds* you can't tell whether a change in score came from your edit or from luck.
Apple's GPU backend (MPS) is still not bit-for-bit repeatable, so a re-run can differ slightly.
Say this if asked "is it reproducible?".

**Image size 256.** The ResNet encoder halves height and width five times, so the side must divide
by 2⁵ = 32. 256 and 352 both do. 352 has 1.89× as many pixels, so roughly that much more time and
memory per step. On an 8 GB M2, 256 keeps a run affordable. *The cost:* small polyps and fine edges
lose detail. *If you used 250:* the scratch U-Net would crash when concatenating a skip connection
(exercise 5).

**ImageNet mean and std.** The pretrained encoder learned its filters on inputs shifted and scaled
by these numbers. *Skip the normalisation at inference only* and the model sees inputs unlike
anything it trained on, and its quality drops without any error message.

**Device.** MPS (Apple GPU), else CUDA, else CPU. The code never assumes a GPU exists.

## 2. `src/data.py`: from files to tensors

**Segmentation labels** are images themselves: one number per pixel, 1 for polyp, 0 for not.

**`load_mask` thresholds at 127.** The masks are JPEGs. JPEG is lossy, so edge pixels come back as
values near, but not exactly, 0 or 255. *Without the threshold* the "label" would contain fractions,
and metrics that expect 0/1 would be wrong.

**BGR → RGB.** OpenCV loads colours in reverse order. *Forget this* in only one place (say, the app)
and polyps turn blue to the model.

**Two interpolation methods.**
- Image: `INTER_AREA` averages the pixels that merge, which avoids jagged aliasing when shrinking.
- Mask: `INTER_NEAREST` copies an existing value, so the result stays strictly 0/1.

**One preprocessing path.** `resize_image` and `to_tensor` are used by training, evaluation, export
and the app. *Train/serve skew* (preprocessing that differs between training and deployment) is one
of the most common real-world ML bugs.

**Augmentation** makes new training examples by changing existing ones in ways that don't change the
truth. With only 800 training images, a model can memorise them; augmentation makes that harder.

| Transform | Real-world reason | Applies to |
|---|---|---|
| flips, 90° rotations | the scope has no fixed "up" | image and mask |
| scale, shift, rotate | camera distance and angle | image and mask |
| colour jitter | lighting, white balance | image only |
| blur, noise | motion, sensor | image only |

Compare with your chest X-ray project, where horizontal flips were banned because they move the
heart to the wrong side. **Augmentation choices come from the imaging physics, not from habit.**

*If the mask weren't transformed with the image*, every flipped sample would teach the wrong pixels.
`albumentations` handles this when you pass `image=` and `mask=` together. *If you augmented
validation or test*, scores would be noisy and not comparable between runs.

**`PolypDataset`** is a PyTorch `Dataset`: it only needs `__len__` and `__getitem__`. A `DataLoader`
calls it to build shuffled batches. We resize once and keep everything in RAM (about 200 MB), so no
time goes into decoding JPEGs every epoch.

**Tensor layout.** NumPy images are (height, width, channels); PyTorch wants (channels, height,
width). That is the `transpose(2, 0, 1)`. A batch adds a first dimension: (B, C, H, W).

**The split.** Train (800) fits weights. Validation (100) makes decisions: best epoch, threshold,
which model to ship. Test (100) is scored after all decisions, and answers "how good is it on unseen
images?". *If you choose anything using the test set*, its score becomes optimistic and meaningless.
The split is saved to `splits/split.json`, so every model sees the same images and others can
reproduce it.

## 3. `src/duplicates.py`: stopping leakage

**Leakage** means information about test cases reaching training. Kvasir-SEG has no patient IDs,
and some images are frames of the same polyp seconds apart. A random split would put some pairs on
both sides, and the model would be rewarded for memorising.

How repeat views are found:
1. **ORB keypoints.** Corner-like points (vessel forks, texture) each get a 256-bit descriptor.
   Distance between two descriptors is the number of differing bits (Hamming distance).
2. **Ratio test.** Keep a match only if the best candidate is clearly closer than the second best.
   Ambiguous matches are mostly wrong.
3. **RANSAC.** Repeatedly fit a rotation + scale + shift to a random few matches and count how many
   other matches agree. Wrong matches scatter randomly; correct ones agree with one transform.
4. **Union-find.** If A matches B and B matches C, all three form one group.
5. A whole group goes into one split.

**Why mask out text and black borders?** The same on-screen text layout appears on thousands of
frames; it would "match" images of different patients.

**Why 8 inliers?** The first draft used 12. Looking at the pairs (`python -m src.review_pairs`
draws them) showed that this missed real repeat views: some pairs with only 8 inliers are obviously
the same polyp. Others with 8 to 10 are clearly different scenes, so no cutoff separates the two
cleanly. The two mistakes cost different amounts. A wrong link only forces two unrelated images into
the same split, which is harmless. A missed link can put twins in train and test, which inflates the
score. So the cutoff is generous. The side effect: a few chains of weak links form groups of 6 and 8
images that mix different scenes. Final result: 41 linked pairs, 27 groups, 65 images.
*Raise the cutoff* and real repeat views slip through.

**What it can't catch:** another polyp from the same patient, or the same polyp from a very different
angle. So the README still calls leakage a limitation. Reducing a risk is not removing it.

## 4. `src/check_data.py`: look before you train

It draws image/mask pairs and augmented versions, and asserts that the splits don't overlap. A
shifted mask, swapped channels or an augmentation that moves only the image can all produce a model
that trains "fine" and is quietly broken. Five minutes of looking is the cheapest test there is.

## 5. `src/models.py`: U-Net

**Convolution.** A small filter (3×3 here) slides over the image; each output value is a weighted sum
of a neighbourhood, with the same weights everywhere. `padding=1` keeps the size. Stacking layers
and downsampling grows the **receptive field**: how much of the input one output value can "see".

**ReLU** (`max(0, x)`) adds non-linearity; without it a stack of convolutions collapses into one.

**Batch normalisation** rescales each channel using the batch's mean and variance during training,
and uses stored running averages at inference. It makes training faster and steadier. This is why
`model.eval()` matters: *forget it* and predictions depend on whatever else is in the batch.

**Encoder** (left side): `DoubleConv` then `MaxPool2d(2)`, four times. Resolution halves, channels
double. Deep features say *what* is present, coarsely.

**Decoder** (right side): a **transposed convolution** learns to upsample by 2, then `DoubleConv`.

**Skip connections** are the idea that makes U-Net work. `torch.cat([upsampled, encoder_output],
dim=1)` stacks the two along channels, so the decoder receives sharp spatial detail that pooling
threw away. *Without them* the expected cost is blurrier boundaries. My small test did not show it (exercise 2),
so treat this as the design reason, not something this project measured.
Concatenation (U-Net) keeps both sets of features separate; addition (ResNet) merges them.

**Head.** A 1×1 convolution turns the 32 features at each pixel into one number, the **logit**.
`sigmoid(logit)` gives a value in (0, 1). The model returns logits because the loss can compute
sigmoid + log in a numerically stable way.

**The pretrained model.** Same U shape, but the encoder is **ResNet34**: 34 layers with *residual
blocks* (`output = input + F(input)`), which let gradients flow through deep networks. Its weights
come from training on ImageNet (1.28 million everyday photos). **Transfer learning:** early filters
for edges, colours and textures are useful for colonoscopy too, so 800 images only have to teach the
polyp-specific part. The decoder starts random in both models.

**Is the comparison fair?** Both get identical data, augmentation, loss, optimiser, epochs and seed.
But the two differ in two ways at once: *size* and *starting weights*. A third run, the ResNet34
U-Net with random weights, separates them. This is an **ablation**: change one thing, measure.

## 6. `src/losses.py`: what "wrong" means

**Binary cross-entropy** per pixel: `-[y·log(p) + (1−y)·log(1−p)]`, averaged over pixels. It is the
negative log-likelihood of the labels, with well-behaved gradients.

**Its weakness here:** the average is dominated by whichever class has more pixels. When a polyp is
2% of the image, predicting nothing at all already scores a low BCE (exercise 1).

**Dice** measures overlap: `2|P∩T| / (|P|+|T|)`. True negatives don't appear, so background size
doesn't matter. **Soft Dice** uses probabilities instead of 0/1 predictions, because a threshold has
zero gradient almost everywhere and the network couldn't learn from it.

**`smooth=1`** avoids dividing by zero and softens gradients for tiny masks.

**Per image, then average.** Each image counts equally. *Pool the whole batch instead* and a big
polyp would drown out a small one in the same batch.

**Why the sum?** BCE gives steady per-pixel gradients, especially early; Dice targets the metric we
care about. *Dice alone* can be unstable; *BCE alone* under-values small foregrounds.

## 7. `src/train.py`: the training loop

Each step: **forward** (predict) → **loss** → **backward** (gradient of the loss for every weight) →
**optimizer step** (move weights against the gradient). One pass over all training images is an
**epoch**.

| Choice | Why | If changed |
|---|---|---|
| AdamW | adapts the step size per weight; weight decay applied correctly | SGD needs more tuning |
| lr 3e-4 | a common safe default for both models | much higher: loss jumps or diverges; much lower: undertrained in 30 epochs |
| cosine schedule | big steps early, small careful steps at the end | constant lr: noisier final epochs |
| weight decay 1e-4 | mild pull of weights towards zero | too high: underfits |
| batch 8 | fits 8 GB comfortably | 1–2: noisy batch-norm statistics |
| `shuffle`, `drop_last` | new order each epoch; no tiny last batch | tiny batches upset batch norm |
| best epoch by val Dice | stops us keeping an overfitted model | choosing by training loss rewards memorising |

**Lines worth explaining:**
- `optimizer.zero_grad()`: PyTorch adds gradients up by default; without this, old ones pile up.
- `model.train()` / `model.eval()`: switches batch-norm behaviour.
- `@torch.no_grad()`: no gradient bookkeeping during validation; less memory, faster.
- `running += loss.detach()` and only then `.item()`: `.item()` forces the CPU to wait for the GPU.
- The checkpoint stores weights **and** the settings that produced them.

**Overfitting** shows up as training loss still falling while validation loss stalls or rises.
Look at `results/figures/training_curves.png` and find where each model stops improving.

**Fairness caveat:** one learning rate for both, not tuned separately. A scratch model might prefer
a different one, or more epochs. Say what you did; don't claim more than that.

## 8. `src/metrics.py`: measuring honestly

- **Dice** = 2TP / (2TP+FP+FN). **IoU** = TP / (TP+FP+FN). Always IoU = Dice / (2 − Dice), so IoU is
  never higher. A Dice of 0.8 is an IoU of 0.67.
- **Precision**: of the marked pixels, how many were polyp. **Recall**: of the polyp pixels, how many
  were marked. In screening, a miss (low recall) usually costs more than an extra mark.
- **Why not pixel accuracy?** With mostly background, "predict nothing" scores high.
- **Per-image mean** (each patient picture counts equally) vs **pooled pixels** (large polyps and
  large images count more). We report both and say which is which.

**Bootstrap confidence interval.** We have 100 test images, a sample of all possible images. Draw 100
of them *with replacement*, compute the mean, repeat 10,000 times, take the middle 95%. It says how
much the score could move just from which images happened to be tested. It does **not** cover a new
hospital, or run-to-run training randomness.

**Resample images, not pixels:** neighbouring pixels are nearly copies of each other, so pretending
they are independent gives absurdly narrow intervals.

**Paired bootstrap.** To compare models, take the *difference per image* and bootstrap that. Both
models find the same images hard, and pairing cancels this out. Two intervals can overlap while the
paired difference is clearly non-zero.

## 9. `src/predict.py`: inference

Resize → normalise → model → sigmoid → **resize probabilities back to the original size** →
threshold. Resizing probabilities before thresholding gives smoother edges than resizing a 0/1 mask.

**Test-time augmentation (TTA):** predict on four flipped copies, flip each answer back, average.
It tends to smooth out errors that depend on orientation, at 4× the inference cost.
*Forget to flip back* and you'd average misaligned masks.

## 10. `src/evaluate.py`: threshold, then test

**Threshold.** 0.5 is not special. A lower threshold marks more pixels (recall up, precision down).
We sweep 19 values on **validation** and keep the best mean Dice; the test set only sees the winner.
A clinical team might instead demand a minimum recall, as you did with sensitivity in Level 1.

**Original resolution.** Scoring at 256×256 would hide the detail lost by shrinking. Papers differ on
this, which is one reason Dice numbers from different papers aren't directly comparable. Different
splits are another.

## 11. `src/compare.py`: choosing and reporting

The headline model is the one with the best **validation** Dice, even if another happens to score
higher on test. Switching to the test winner afterwards would be choosing with the test set.

Read intervals before ranking: if the paired difference's interval includes zero, 100 images can't
tell the two apart.

## 12. `src/failure.py`: the part interviewers care about

An average hides *who* the model fails on. We split test images by size, number of polyps, glare,
colour contrast, and whether the polyp runs off the frame, and look at the best and worst cases.

- **Connected components** count separate blobs in a mask.
- **Glare proxy:** very bright, nearly colourless pixels.
- **Contrast proxy:** colour distance (CIELAB space, built to match human perception) between the
  polyp and a ring around it.
- **Spearman correlation:** correlation of ranks; catches any steadily rising or falling relation.

These are proxies. "Flat polyp" is a 3D property that can't be measured from a 2D mask, so we don't
claim to. With 100 images split many ways, some differences appear by chance. Call them leads.

## 13. `src/export_onnx.py`: leaving PyTorch

**ONNX** stores the network as a graph of standard operations that other runtimes can execute.
**Parity check:** same input, compare outputs. An export that silently differs is worse than none.
**Timing:** warm up first; report the **median** (typical) and **p95** (slow tail) milliseconds;
separate model-only time from end-to-end time. Real-time video at 25 frames per second allows
40 ms per frame.

## 14. `app.py`: the demo

Loads the selected model once, reuses `Predictor` (same path as the evaluation), and shows the mask
and area. **Area % is a share of the picture**, not millimetres: moving the camera closer changes it.
The disclaimer matters; a demo without one invites misuse.

## 15. `tests/test_core.py`: guard the quiet bugs

Run `python -m pytest -q`. The tests cover metric arithmetic on a hand-computed example, output
shapes, flip reversal, group-keeping in the split. A wrong metric doesn't crash; it just reports a
wrong number.

---

## 16. `src/external.py`: does it work somewhere else?

A test split from the same dataset answers "does it work on more images like these?". It does not
answer "does it work at another hospital?". **External validation** takes the finished model, changes
nothing, and scores it on data from a different source.

Rules the script follows, and why:

- **Thresholds come from Kvasir validation.** Re-tuning on the new data would answer a different,
  easier question.
- **The drop from Kvasir uses an unpaired bootstrap.** Model comparisons were *paired* (same images,
  two models). Here it is one model on two different sets of images, so each set is resampled on its
  own.
- **Check overlap between sets.** All 60 CVC-300 images turned out to be inside CVC-ColonDB. Counting
  both would count the same evidence twice.

The shipped model went from 0.894 to 0.649 on ETIS. This is **domain shift**: camera, resolution,
lighting, patients, annotators and polyp sizes all differ. One test cannot separate them.

`src/colour_fix.py` and `--augment strong` in `src/train.py` are two attempts to reduce the drop.
They are **exploratory**: they were tried after seeing the external result, so any gain needs
confirming on data nobody has looked at. Neither gave a clear gain: on ETIS, stronger augmentation
changed Dice by +0.020 (−0.006 to +0.046) and colour transfer by −0.008 (−0.026 to +0.011). A
negative result is still a result. Report it, and do not keep trying fixes until one looks good on
the external set, because then it is no longer external.

# Try this yourself

Write your guess down **before** running each one. Run from the project folder with the virtual
environment active (`source .venv/bin/activate`). None of these touches the test set or
overwrites a trained model.

## Exercise 1: why plain BCE struggles

```bash
python -c "
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from src.losses import soft_dice_loss
for share in (0.40, 0.11, 0.02, 0.005):
    mask = torch.zeros(1, 1, 200, 200)
    mask.view(-1)[: int(share * 40000)] = 1
    nothing = torch.full_like(mask, -5.0)  # 'no polyp anywhere'
    print(f'polyp {share:6.1%}  BCE {bce(nothing, mask).item():.3f}  Dice loss {soft_dice_loss(nothing, mask).item():.3f}')
"
```

**You should see**

| Polyp share | BCE | Dice loss |
|---:|---:|---:|
| 40% | 2.007 | 0.987 |
| 11% | 0.557 | 0.987 |
| 2% | 0.107 | 0.989 |
| 0.5% | 0.032 | 0.992 |

The same total failure costs BCE about 60 times less on the smallest polyp than on the largest.
Dice loss stays near 1. Now change `-5.0` to `-2.0` and explain what moves.

## Exercise 2: remove the skip connections

```bash
python -m exercises.skip_connections
```

This asks both networks to memorise the same 32 training images for 80 epochs (about 5 to 10
minutes).

**You should see** no clear winner:

| Epoch | With skips | Skips removed |
|---:|---:|---:|
| 20 | 0.540 | 0.491 |
| 40 | 0.675 | 0.743 |
| 60 | 0.706 | 0.748 |
| 80 | 0.827 | 0.859 |

(Dice on the 32 memorised images.) This does **not** show the textbook benefit; at epoch 80 the
version without skips is slightly ahead. The experiment is too small to settle it: one seed, scores
that jump by more than 0.1 between checkpoints, large smooth shapes that need little fine detail,
and neither network finished learning. The usual argument for skips comes from the U-Net paper and
wide experience, not from this run. If asked, say exactly that.

Try: run longer, use three seeds, or compare only boundary pixels. Decide beforehand what result
would change your mind.

## Exercise 3: move the threshold (needs a trained model)

```bash
python -m exercises.threshold resnet34
```

**You should see** (validation images):

| Threshold | Pixel precision | Pixel recall | Mean Dice |
|---:|---:|---:|---:|
| 0.05 | 0.832 | 0.955 | 0.884 |
| 0.20 | 0.899 | 0.935 | 0.904 |
| 0.50 | 0.932 | 0.909 | 0.907 |
| 0.80 | 0.953 | 0.870 | 0.893 |
| 0.95 | 0.974 | 0.804 | 0.866 |

Precision rises and recall falls as the threshold goes up, while Dice stays nearly flat in the
middle. Which threshold would you pick if missing polyp tissue cost five times more than a false
alarm? (This run has no TTA, so numbers differ slightly from the shipped model's.)

## Exercise 4: what a random split would have leaked

```bash
python -m exercises.leakage
```

**You should see** 27 repeat-view groups (65 images). With a plain random split, seeds 0 to 4 break
10 to 14 groups apart and leave 4 to 7 of the 100 test images with a linked image in training. Some
links are weak chance matches, so treat these counts as an upper estimate of real twins.

## Exercise 5: break the shapes

```bash
python -c "
import torch
from src.models import UNet
for side in (256, 240, 250):
    print(side, UNet()(torch.zeros(1, 3, side, side)).shape)
"
```

**You should see** 256 and 240 work, then 250 fail with
`Sizes of tensors must match except in dimension 1. Expected size 30 but got size 31`.
The encoder halves the side four times, so it must divide by 16. Work out by hand where 250
goes wrong: 250, 125, 62, 31, then the bottleneck. What does doubling the bottleneck side give,
and what is the side of the encoder map it has to join?

## Exercise 6: is it the polyps or the place? (needs `src.external` to have run)

```bash
python -m exercises.size_mix
```

**You should see**

| Images from | Own size mix | Kvasir size mix |
|---|---:|---:|
| Kvasir test | 0.894 | 0.894 |
| ETIS-Larib | 0.649 | 0.786 |
| CVC-ClinicDB (62) | 0.806 | 0.804 |
| CVC-ColonDB | 0.754 | 0.702 |
| CVC-300 | 0.872 | 0.930 |

The second column averages each source's three per-size scores using Kvasir's proportions (34, 33,
33). Why does ETIS go up and ColonDB go down? Why should you ignore the CVC-300 figure? (Look at how
many images are in its medium and large bins.) What would still differ between ETIS and Kvasir even
if both had identical polyp sizes?
