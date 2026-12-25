# Experiment matrix

## Pilots done

### P1. Is ice better defined by voids than by low density?

`scripts/pilot_ice_definition.py`. Parameters were chosen on 81 graded tiles from 25 patients and
compared on 39 tiles from 12 other patients. "Ice" means more than 5% of the tile.

| Held-out patients | Recall | Precision | Specificity | F1 | Extent error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Density rule (inherited) | 0.875 | 0.724 | 0.467 | 0.792 | 0.164 |
| Single-label network (inherited) | 0.875 | 0.677 | 0.333 | 0.764 | 0.209 |
| Void rule | 0.792 | 0.704 | 0.467 | 0.745 | 0.195 |

**Result: no.** The void rule did not beat the density rule. F1 differed by -0.047, with a 95% patient
interval of -0.121 to 0.000.

**The reference limits this result.** Specificity is poor for every method, and visual review shows why:
the grading contradicts the pictures on several tiles (solid tissue graded 22% ice, shredded tissue
graded 0%). With 12 patients and labels like these, no two sensible methods can be told apart.

**Consequences.** The void rule is not used as *the* ice label. Pixels both rules agree on are labelled;
the rest are unknown. The void parameters in the configuration are the ones written down before the
pilot, not the ones it selected, which lay on the edge of the search grid.

### P2. Do the void map and its link help?

The same network with and without both: 8 epochs of 3,000 tiles, started from the single-label network's
weights, one seed, 13 minutes each on the laptop GPU. Drawn artifacts on 400 tiles from 57 validation
patients:

| | With void map and link | Without |
| --- | ---: | ---: |
| Mean Dice, 13 classes | 0.833 | **0.855** |
| Mean average precision | 0.856 | **0.884** |
| Ice, Dice [95% interval] | 0.911 [0.896, 0.925] | **0.925** [0.912, 0.938] |
| Single voids, Dice | 0.804 | no such output |

Graded tiles, 39 from 12 held-out patients: ice recall 0.79 with and 0.88 without; precision 0.66 and 0.72.

**Result: no benefit.** The variant without them was slightly better almost everywhere. The intervals
overlap for ice and for most classes, and one seed cannot separate a small loss from chance. Nothing here supports
hypothesis H3.

**What this does not settle.** The ice labels leave out the disputed tissue, which is where the link was
meant to help, so this comparison could hardly have shown a benefit. It needs human labels, and the
void map and the link tested apart.

**Consequence.** The void map stays available because outlining single voids is useful in itself. It is not
put forward as an improvement. Both runs record commit `2be057f`; they started one commit earlier, with
identical training code.

**Seen in close-ups.** Ice outlines follow real holes, including on TCGA-15-1446, which looks intact from
afar. Large holes are outlined reliably. Fields of many small holes are often left out, and one torn area was
called ice.

### P3. Do drawn folds teach the model real ones?

Three development slides with long dark bands, two of them unmistakable folds. The table shows the P2
model with void map and link; the one without calls at most 0.003% of any of these sections fold. GrandQC, trained on real FFPE folds, for comparison.

| Slide | GrandQC: share of section called fold | Ours | Share of GrandQC's folds ours finds |
| --- | ---: | ---: | ---: |
| TCGA-15-1446-01A-01-BS1 | 5.2% | 0.02% | 0.4% |
| TCGA-26-6174-01A-01-BS1 | 9.0% | 0.00% | 0% |
| TCGA-76-6285-01A-01-BS1 | 20.9% | 0.00% | 0% |

**Result: no.** Dice on drawn folds is 0.89, and real folds get a probability near zero.

GrandQC is not the truth here. It marks the bands but also whole tile-shaped blocks around them, and on
TCGA-26-6174 it calls 75% of a largely readable section out of focus. Neither tool is usable for folds on
frozen tissue as it stands.

**A likely cause, not yet tested:** a real fold band is often as wide as a whole tile or wider. The
network then sees uniformly dark tissue and no edge. That would make this the first concrete case for a
wider view (experiment 3). Real folds as training examples are the other remedy.

### P4. Does the tissue mask hide damage?

It did. The inherited tissue detector leaves out tissue reduced to a thin lace. On TCGA-76-6285 it saw 2% and
8% tissue in the two worst areas, while the model gave them a mean ice probability of 0.56 and 0.77. The
mask then deleted the finding.

The section is now found from any trace of material above glass. On ten slides from ten sites it grew
by 5 to 42%. Ice on TCGA-76-6285 rose from 45% to 55% of the section, with the same model.

The prior project uses the same detector, so its tissue areas and ice burdens may be too low on heavily
damaged slides. That has not been checked there.

### P5. Does seeing wide help?

One network trained on views from 0.25 to 8 um/px, 12 epochs of 5,000 views, drawn artifacts only. The
answers at 0.5, 2 and 8 um/px were combined with learned weights and scored on 60 canvases of 2 mm from 57
validation patients, each patient with weights learned without them.

| Views | Mean Dice, 13 classes, drawn artifacts |
| --- | ---: |
| Close only (0.5 um/px) | 0.629 |
| Middle only (2 um/px) | 0.639 |
| Wide only (8 um/px) | 0.107 |
| Combined | **0.705** |

These canvases are harder than the tiles of P2 and the numbers cannot be compared with it. Staining defects
were not recognised at all on them (Dice 0.00).

**On real folds** the combination still found next to nothing (at most 0.8% of what GrandQC marks). Looking at
each zoom by itself showed why. Mean fold probability on the dark band, against elsewhere:

| Slide | 0.5 and 1 um/px | 2 um/px | 4 um/px | 8 um/px |
| --- | ---: | ---: | ---: | ---: |
| TCGA-15-1446 | 0.00 | 0.00 | 0.00 | **0.35** / 0.00 |
| TCGA-26-6174 | 0.02 or less | 0.00 | **0.83** / 0.15 | 0.00 |
| TCGA-76-6285 | 0.03 or less | 0.24 / 0.01 | **0.32** / 0.00 | **0.31** / 0.00 |

Every real fold was seen by a wide view and none by a close one, and the close view then outvoted the wide
ones. **Wide views are necessary for folds.** Which one works differs from fold to fold, so drawn folds are
still a poor teacher.

**Consequences.** The closest view has no say on folds. The 4 um/px view joined the combination. Folds are now
also learned from real tissue: `foldmaps.py` measures long, narrow strips at least 1.6 times as dense as the
tissue on both sides. Of 20 such strips looked at, about 16 were convincing folds or wrinkles, judged by eye and
not by a pathologist. It found 894 strips on 253 slides of the training and validation patients.

### P6. Do folds measured on real slides teach the model real folds?

The model of P5 trained for 8 more epochs with measured folds as labels, more wide views placed on them, no say
for the closest view on folds, and 4 um/px added. Run `...voidZoom_1bf7dc6a1d`, one seed.

| Slide | GrandQC's folds found, P5 | Now | Our folds that lie inside GrandQC's |
| --- | ---: | ---: | ---: |
| TCGA-15-1446 (validation) | 0.8% | 34% | 73% |
| TCGA-26-6174 (validation) | 0.0% | 19% | 95% |
| TCGA-76-6285 (held-out site) | 0.0% | 5% | 83% |

**Result: yes.** On all three slides the dark strips are now outlined closely. The low share of GrandQC's folds is
mostly GrandQC's doing: it marks square blocks around the strips. That is a judgement by eye.

Eight more slides were drawn at random from the two development test arms and all of them were looked at. Fold
masks follow dark strips on those that have them. On TCGA-76-4934 the model marked a blurred area ending in a
straight line, which proved to be a scanner stripe out of focus: the picture is half as sharp on that side.

Mistakes seen: black ink was also called a fold (fixed: nothing is said about tissue under opaque material any
more), and some dark section edges are marked as folds without clearly being folded.

Drawn and measured artifacts on 50 canvases from 50 validation patients, each scored with weights learned without
them:

| Views | Mean Dice, 13 classes |
| --- | ---: |
| Close only | 0.602 |
| 2 um/px only | 0.646 |
| 4 um/px only | 0.470 |
| 8 um/px only | 0.104 |
| Combined | **0.751** |

Weak classes: staining defect 0.16, compression 0.40, fold 0.61, fragmentation 0.67. The widest view adds almost
nothing here and may not be worth keeping.

On the graded tiles the model is no better than before (ice recall 0.75, precision 0.67). They show the closest
view alone and are too noisy to rank models (P1).

### P7. Do the usual tricks at test time help?

The model of P6 on the same 50 canvases, nothing trained again:

| | Mean Dice |
| --- | ---: |
| As it is | 0.751 |
| Average over four orientations, about four times slower | 0.756 |
| Average over two checkpoints | 0.755 |

**Result: not worth it.** The gain is smaller than the uncertainty. The exercise showed something else: on these
canvases staining defects rested on one patient and compression on three. Their scores meant little.

### P8. A stronger network and eight changes to the training

First the test was repaired. It now has 96 canvases in which the artifacts are dealt out in turn, so that every
class occurs with 13 patients or more. The model of P6 scores 0.748 on it.

Then everything thought to help was changed at once: more practice on weak classes, a cost of misses per class, the
slide's own colours as an input, doubt where an earlier model disagrees with the labels, answers of the wide view
as an input to the close one, steadiness on unlabelled tissue, and rules on size and shape. Two networks were
trained alike, from scratch, for 16 rounds of 4,800 views.

| Class | Patients | P6 | New, large (EfficientNetV2-S) | New, small (EfficientNet-B0) |
| --- | ---: | ---: | ---: | ---: |
| fold | 27 | 0.43 [0.27, 0.53] | 0.22 [0.12, 0.33] | 0.30 [0.19, 0.41] |
| darkSpot | 22 | 0.95 [0.93, 0.96] | 0.28 [0.14, 0.43] | 0.27 [0.12, 0.43] |
| foreignObject | 22 | 0.88 [0.78, 0.94] | 0.20 [0.08, 0.36] | 0.30 [0.13, 0.49] |
| bubbleEdge | 22 | 0.90 [0.82, 0.96] | 0.54 [0.40, 0.66] | 0.60 [0.46, 0.71] |
| outOfFocus | 22 | 0.79 [0.70, 0.84] | 0.55 [0.42, 0.65] | 0.56 [0.42, 0.65] |
| iceCrystal | 56 | 0.89 [0.86, 0.91] | 0.85 [0.82, 0.88] | 0.85 [0.81, 0.88] |
| tear | 13 | 0.91 [0.83, 0.96] | 0.31 [0.13, 0.49] | 0.61 [0.42, 0.74] |
| markingDye | 23 | 0.91 [0.84, 0.95] | 0.64 [0.50, 0.73] | 0.70 [0.56, 0.79] |
| fragmentation | 22 | 0.73 [0.67, 0.79] | 0.58 [0.46, 0.67] | 0.49 [0.35, 0.59] |
| chatter | 22 | 0.86 [0.78, 0.91] | 0.48 [0.37, 0.57] | 0.48 [0.37, 0.57] |
| compression | 22 | 0.05 [0.03, 0.07] | 0.09 [0.05, 0.13] | 0.08 [0.03, 0.13] |
| bloodPooling | 22 | 0.92 [0.87, 0.96] | 0.73 [0.59, 0.85] | 0.82 [0.72, 0.90] |
| stainDefect | 22 | 0.50 [0.35, 0.62] | 0.23 [0.17, 0.32] | 0.25 [0.18, 0.33] |
| iceVoid | 57 | 0.76 [0.72, 0.79] | 0.70 [0.65, 0.75] | 0.68 [0.62, 0.72] |
| **Mean of 13** | | **0.748** | **0.438** | **0.485** |

Dice with 95% intervals over patients. One seed each.

**This comparison was not fair and decides nothing about the network or the changes.** The model of P6 did not start
from scratch. It continued the artifact network of the prior project, which had been trained on drawn artifacts for
37 rounds of 12,660 tiles, and then saw 96,000 views more: about 560,000 in all. The two new networks started from
photographs and saw 77,000. That they are worse shows how much training this takes, and no more. The mistake was
noticed only afterwards, from the first round of P6 being better than the last of the new ones.

On real folds the large network marked 24% of GrandQC's folds on TCGA-15-1446 against 34% for P6, 5% against 19% on
TCGA-26-6174 and 2% against 5% on TCGA-76-6285.

A weakness of the new training did turn up on the way. Each step took three views from each of two canvases, so it
showed two pieces of tissue where P6 had seen eight. Mixing the canvases over the steps raised the validation average
precision of a short run from scratch (three rounds of 3,600 views, small network, one seed) from 0.332 to 0.407,
with a quarter fewer steps. This is now the way views are cut.

**The rules on size and shape do not help either.** Scored the same way with and without them (weights from one half
of the patients, applied to the other), mean Dice went from 0.749 to 0.745 for P6, 0.466 to 0.461 for the large network and
0.517 to 0.514 for the small one. All three lost most on folds, 0.02 to 0.05, and fragmentation lost 0.02 to 0.03. No
class gained more than 0.01. The rule on the shape of folds was therefore removed, and folds and fragments are only
dropped below 400 um2, as before.

### P9. The eight changes again, from the same starting point

P8 was not fair, so it was repeated. Both runs continue the model of P6 for 8 rounds of 4,800 views, with the same small
network. One uses the training of P6 unchanged, the other the new one. The first shows what more training does by
itself.

| Class | P6 | P6, trained on as before (`1b802bffa0`) | P6, trained on with the changes (`4daed13932`) |
| --- | ---: | ---: | ---: |
| fold | 0.43 [0.27, 0.53] | 0.38 [0.23, 0.48] | 0.43 [0.27, 0.54] |
| darkSpot | 0.95 [0.93, 0.96] | 0.96 [0.94, 0.96] | 0.95 [0.93, 0.97] |
| foreignObject | 0.88 [0.78, 0.94] | 0.87 [0.78, 0.93] | 0.90 [0.82, 0.95] |
| bubbleEdge | 0.90 [0.82, 0.96] | 0.88 [0.81, 0.95] | 0.96 [0.92, 0.98] |
| outOfFocus | 0.79 [0.70, 0.84] | 0.77 [0.68, 0.83] | 0.80 [0.72, 0.85] |
| iceCrystal | 0.89 [0.86, 0.91] | 0.89 [0.87, 0.92] | 0.90 [0.88, 0.92] |
| tear | 0.91 [0.83, 0.96] | 0.91 [0.85, 0.95] | 0.90 [0.83, 0.95] |
| markingDye | 0.91 [0.84, 0.95] | 0.92 [0.88, 0.95] | 0.93 [0.88, 0.95] |
| fragmentation | 0.73 [0.67, 0.79] | 0.75 [0.69, 0.80] | 0.74 [0.67, 0.79] |
| chatter | 0.86 [0.78, 0.91] | 0.83 [0.72, 0.90] | 0.83 [0.72, 0.89] |
| compression | 0.05 [0.03, 0.07] | 0.03 [0.01, 0.06] | 0.62 [0.48, 0.70] |
| bloodPooling | 0.92 [0.87, 0.96] | 0.93 [0.88, 0.96] | 0.91 [0.85, 0.96] |
| stainDefect | 0.50 [0.35, 0.62] | 0.51 [0.36, 0.64] | 0.44 [0.28, 0.56] |
| iceVoid | 0.76 [0.72, 0.79] | 0.77 [0.73, 0.80] | 0.76 [0.71, 0.79] |
| **Mean of 13** | **0.748** | **0.742** | **0.793** |
| **Mean without compression** | **0.806** | **0.801** | **0.807** |

Dice with 95% intervals over patients, on the 96 canvases of P8. One seed each.

**Result: no gain that this test can show, apart from compression, and that one is not a fair win.** More training by
itself does nothing. With the changes the mean rises by 0.045, all of it from compression. But compression is also
drawn differently since the changes: as tissue that is really squeezed, and no longer as any tissue that was moved.
The test is drawn the new way, which the other two models never saw. The score says that the new drawing can be
learned. It does not say that real compression is found better. Staining defects are drawn in the new way too, and
there the new model did not score better.

The control run was what showed this. Against P6 alone the change would have been reported as an improvement.

### P10. Real ink, and a cut-off set on real folds

Scoring P6 and P9 on folds measured on real slides, and not on drawings, showed two faults that the drawn test had hidden.

1. **Ink was called a fold.** Real green and blue marking ink is a dark band along the section. On the test patients 43%
   of what P6 calls a fold is ink. The changes of P9 made this worse. Nothing had ever told the network what real ink is.
2. **The cut-off for folds was wrong.** On 18 validation slides, ink left out, the models of P6 and P9 ranked real folds
   about equally well (average precision 0.60 and 0.59). But with the cut-offs learned on drawn folds P9 found 41% of
   them and P6 74%.

So coloured ink is now measured on real slides by its hue (118 slides of 78 training patients have some) and taught as
ink. The model of P9 was trained on with it for 8 rounds of 4,800 views (`3a577d73c1`). For both models the cut-off for
folds was then set on 41 validation patients: 0.37 to 0.57 for P6, 0.17 to 0.10 for the new one.

Whole real slides, one per patient, 44 patients of `testInternal`, whom neither the training nor the cut-offs had seen:

| | Patients | P6 | P10 (`3a577d73c1`) | Difference in Dice |
| --- | ---: | ---: | ---: | ---: |
| Folds, Dice | 44 | 0.42 [0.30, 0.54] | 0.56 [0.48, 0.63] | +0.14 [+0.05, +0.23] |
| Folds, recall / precision | 44 | 0.53 / 0.35 | 0.58 / 0.55 | |
| Folds, patients without ink, Dice | 27 | 0.57 [0.44, 0.66] | 0.60 [0.46, 0.69] | +0.03 [-0.01, +0.06] |
| Ink, Dice | 44 | 0.85 [0.81, 0.87] | 0.98 [0.97, 0.99] | +0.13 [+0.11, +0.17] |
| Share of the folds found that is ink | 44 | 43% | 0% | |

95% intervals over patients. One seed.

**Result: real ink is no longer mistaken for a fold, and that explains the gain.** Where there is no ink, no difference
between the two models can be shown.

What these numbers do not say:

* The reference is a measurement and not a person. For ink it is the same rule the network was taught with, so 0.98 means
  that the rule was learned and carries over to other patients. It says nothing on ink of other colours.
* The rule for folds misses real folds, which by eye the networks do find. Precision is therefore a lower bound.
* Four test slides drawn at random were looked at by eye. One has black ink dots: the new model marks nearly all of
  them, P6 missed most. On the same slide the new model calls part of a vessel full of blood a fold.

On drawings (96 canvases, drawn again because the labels changed) the mean Dice is 0.739 for P6 and 0.784 for P10.
Without compression it is 0.796 and 0.798, which is no difference that can be shown (+0.002 [-0.015, +0.019]). This is
the test that had missed both faults.

The model was chosen on these 44 patients, so they can no longer give an unbiased score. `testExternal` and `lockedTest`
have not been used.

### P11. The large network, taught by the small one

The large network of P8 (EfficientNetV2-S with attention, 22.4 million weights against 6.3) was trained on for 30 rounds
of 4,800 views, 4.5 hours, with the model of P10 as a teacher (`60aba555a1`). The cut-off for folds was set on the same
41 validation patients for every model, so P9 is scored again here with a cut-off that suits it.

Whole real slides, 44 patients of `testInternal`, Dice:

| | P10, small | P11, large | P11 minus P10 | P6 | P9, control (`1b802bffa0`) | P9, changes (`4daed13932`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Folds | 0.56 [0.48, 0.63] | 0.59 [0.51, 0.66] | +0.024 [+0.002, +0.051] | 0.42 | 0.38 | 0.18 |
| Folds, 27 patients without ink | 0.60 [0.46, 0.69] | 0.62 [0.50, 0.70] | +0.019 [-0.009, +0.059] | 0.57 | 0.58 | 0.57 |
| Ink | 0.98 [0.97, 0.99] | 0.98 [0.95, 0.98] | -0.008 [-0.023, -0.002] | 0.85 | 0.68 | 0.64 |

Average precision for real folds on the 41 validation patients: 0.70 for P11, 0.63 for P10, 0.65 and 0.61 for P9, 0.60 for P6.

Drawn test, 96 canvases, Dice. For the classes not listed no difference can be shown:

| | P10, small | P11, large | P10 minus P11 |
| --- | ---: | ---: | ---: |
| darkSpot | 0.95 | 0.71 | +0.25 [+0.14, +0.43] |
| foreignObject | 0.90 | 0.48 | +0.42 [+0.25, +0.59] |
| bubbleEdge | 0.94 | 0.72 | +0.22 [+0.14, +0.32] |
| outOfFocus | 0.82 | 0.68 | +0.15 [+0.08, +0.22] |
| stainDefect | 0.44 | 0.21 | +0.22 [+0.09, +0.33] |
| markingDye | 0.92 | 0.89 | +0.03 [+0.01, +0.06] |
| **Mean of 13** | **0.784** | **0.681** | |
| **Mean without compression** | **0.798** | **0.684** | +0.115 [+0.094, +0.134] |

95% intervals over patients. One seed each.

**Result: the large network is not the better model overall.** It has caught up on what is measured on real tissue (ice, voids,
folds, ink) and is far behind on five drawn classes. For folds it is slightly ahead. That lead is small and one of several
comparisons, and it cannot be shown where there is no ink, but the validation patients point the same way.

The teacher did help it along: validation average precision rose from 0.56 to 0.72, where 16 rounds without a teacher had ended
at 0.51 (on slightly different canvases). It has still seen far fewer views than the small one, about 220,000 against
640,000. In the last five rounds it hardly improved, but by then the learning rate had almost run out, so this does not show
that it has reached its limit.

By eye, on four test slides, two of them drawn at random: both find the same large folds, several of which the rule behind
the reference misses. The large network no longer calls the vessel full of blood on TCGA-15-1447 a fold and covers the
black ink dots more fully, but it calls some blood-rich tissue on that slide ink.

**Decision:** the small network is used, with the model of P10 as the best one. The large network is not taken further.

**Correction to P9.** With a cut-off that suits it the model with the changes finds real folds as well as P6 where there is no
ink (0.57 each). Its low total comes from ink: 71% of what it calls a fold is ink.

**The lesson of P1 to P6:** artifacts measured on real tissue transfer to real slides (ice, folds). Drawn ones do
so only sometimes (focus did, folds did not). Every class trained on drawings alone has to be checked on real
examples before it is trusted.

## Planned

Priority 1 comes first. "Blocked by" is what has to exist before the result would mean anything.

| # | Experiment | Priority | Blocked by |
| --- | --- | :-: | --- |
| 0 | Agreement between two human readers | 1 | Annotation |
| 5 | Ice against fat, vessels, oedema and sparse tissue | 1 | Annotation, with those tissues named |
| 1 | Baselines: density rule, single-label network, GrandQC, BigpictureQC, U-Net++, SegFormer | 1 | Annotation |
| 12 | Ablation: void map, link, unknown labels | 1 | Annotation |
| 4 | One label per pixel against independent masks, inside real overlaps | 1 | Masks drawn per class |
| 8 | Unseen sites (32, 76; 08 in the locked arm) | 2 | Annotation |
| 7 | Unseen organs | 2 | Downloads, split version 2, annotation |
| 9 | Calibration and selective use | 2 | Annotation |
| 6 | Rare classes: weighting, sampling or loss | 2 | Annotation, enough examples |
| 3 | Wide context | 3 | Errors that context would fix; seam-free drawing |
| 2 | Pathology encoders, frozen, with an adapter | 3 | Experiment 1; licences |
| 10 | Whole-slide speed, memory and stitching | 3 | -- |
| 11 | External frozen cohort | 3 | No such cohort identified yet |
