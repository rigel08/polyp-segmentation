# Interview questions for this project

Thirteen questions a medical-imaging interviewer could ask, with short answers. Don't memorise the
wording. Make sure you can draw the U-Net, write the Dice formula and quote your numbers.

## 1. Why segmentation instead of classification or detection?

Classification says whether an image has a polyp; detection gives a box; segmentation labels every
pixel, giving outline and relative size. Size and margins matter for deciding how to remove a polyp.
The cost is that pixel masks are far more expensive to annotate than image labels.

## 2. Walk me through U-Net. Why the skip connections?

An encoder halves resolution and doubles channels to learn what is in the image; a decoder upsamples
back to full resolution. Pooling throws away exact positions, so each skip connection concatenates
the same-resolution encoder features onto the decoder, restoring sharp boundaries. A 1×1 convolution
then gives one logit per pixel. If asked for proof: my small memorisation test with the skips removed
showed no clear difference (one seed, 32 images), so I rely on the design reasoning and the U-Net
paper, not my own measurement.

## 3. Why Dice + BCE? What goes wrong with BCE alone?

BCE averages over pixels, so with a small polyp the background dominates. For a polyp covering 2% of
an image, predicting nothing gives a BCE of about 0.11 but a Dice loss of about 0.99. Dice ignores
true negatives and measures overlap directly; BCE contributes steadier per-pixel gradients.

## 4. Dice or IoU? Why not accuracy?

Both measure overlap and rank any single prediction the same way, since IoU = Dice / (2 − Dice); IoU
is always the lower number. Averages over images can still rank two models differently, because IoU
punishes bad images relatively harder. Accuracy is useless with imbalance: predicting no polyp
anywhere would score about as high as the background fraction.

## 5. What were your results, and how sure are you?

On 100 held-out images the best model (ResNet34 U-Net, ImageNet encoder, flip TTA) had mean Dice
0.894 (95% CI 0.862 to 0.920), IoU 0.832, pixel precision 0.927 and recall 0.894. The interval is a
bootstrap over test images. It does not cover training randomness, because I ran one seed, and it
says nothing about other hospitals; on outside data the score was clearly lower (question 11). Three images scored below 0.5 and one polyp was missed entirely.

## 6. How much did pretraining actually help?

I separated it from network size with a control: the same ResNet34 U-Net with random weights.
ImageNet weights added 0.069 Dice (paired 95% CI 0.031 to 0.110). The bigger network without them
beat my small U-Net by only 0.028, with an interval that includes zero (-0.002 to 0.059). So most of
the gain came from pretraining, under this 30-epoch budget. With much longer training the gap might
shrink; I did not test that.

## 7. How did you prevent leakage?

There are no patient IDs, and some images show one polyp moments apart. I matched ORB features
between all image pairs, verified matches with RANSAC, and kept each linked group in one split
(41 pairs, 27 groups, 65 images). I looked at the pairs and lowered the cutoff because it missed
real repeats; generous linking is the cheap mistake. It still cannot catch other views of the same
patient, so I list leakage as a limitation.

## 8. How did you choose the threshold and the model?

Both on validation only. I swept 19 thresholds and kept the best mean Dice (0.40 for the shipped
model), and picked the model with the highest validation Dice. The TTA margin on validation was tiny
(0.911 against 0.908), so I would not claim much from it; on test it added 0.022 (CI 0.003 to 0.045).
In a clinic I might fix a minimum recall instead, since a missed polyp costs more than extra outline.

## 9. Where does it fail?

The worst cases include a tiny dim region at the edge (missed), broad or low lesions only partly
marked, a second bump marked where there is no annotation, and over-spreading in inflamed tissue.
Subgroups by size, polyp count, glare and contrast had overlapping intervals, so I treat patterns
such as lower recall with several polyps (0.80 against 0.92) as leads, not findings.

## 10. Could this be used in a colonoscopy suite tomorrow?

No. It has only seen images that contain a polyp, so its false-alarm rate on normal colon is
unknown. It was tested on stills only, not video, and it lost much accuracy on outside images. The ResNet34 export
takes about 80 ms per image on an M2 CPU without TTA, short of 25 frames per second. I would need
external validation, normal frames, per-polyp detection metrics, calibration, a prospective study
and regulatory approval.

## 11. Does it generalise to another centre?

Not well enough. Without retraining or retuning, Dice fell from 0.894 on Kvasir to 0.649 (95% CI
0.598 to 0.699) on ETIS-Larib, 0.754 on CVC-ColonDB and 0.806 on a 62-image CVC-ClinicDB subset. The
pretrained model still beat the other two everywhere. The frames come from a limited number of
videos, so those intervals are too narrow.

## 12. Why did it drop, and how would you find out?

I can't say why from this test, because camera, resolution, lighting, annotators and polyp mix all
change together. One clear lead is size: 157 of 196 ETIS polyps cover at most 7.1% of the image and
average 0.588, while its larger ones score about as well as Kvasir. ColonDB does not follow that
pattern: its large polyps do worst. To find out I would change one factor at a time, for example a
larger input size for small polyps, chosen on validation data, then confirmed on a source I have not
looked at.

## 13. Did your fixes work, and can you trust that number?

No clear gain. On ETIS, stronger augmentation moved Dice from 0.649 to 0.669 (paired change +0.020,
95% CI -0.006 to +0.046) and colour transfer to 0.641 (-0.008, -0.026 to +0.011). Every interval on
every set included zero. I ran each once, after seeing the external scores, and did not change the
shipped model. It hints that colour is not the main problem, but does not prove it.

