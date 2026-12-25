# Model

## What the network is told

A picture alone leaves questions open, so besides the picture the network gets three facts. Each starts without
effect on the result and can be switched off to measure what it is worth.

| Told | Why | Setting |
| --- | --- | --- |
| **Zoom:** microns per pixel | The same texture is an ice void close up and a tear from afar | `zoomConditioning` |
| **The slide's own colours:** five shades from its palest to its densest tissue | "Too dark" only means something next to the rest of the slide | `slideReference` |
| **What a wider view saw** at this place | A close view cannot show that it lies inside a fold | `sharedContext` |

## Structure

```
picture + distance from the slide's middle shade
   -> encoder, EfficientNetV2-S -> decoder, U-Net with attention -> 13 artifact maps + void map
          ^ zoom and shades scale and shift     ^
          ^ answers of the wider view

8 um view -> 4 um view -> 2 um view -> 0.5 um view      each hears from the one before
      \__________\___________\____________\-> weights per class -> one probability per class
```

22 million parameters, 3.5 times the earlier EfficientNet-B0 model. It was chosen over ConvNeXt-T and
MiT-B2 because it keeps features at half resolution, which voids of ten pixels need, and was the fastest of the
three on the 8 GB laptop card.

Every view returns 14 independent maps: 13 artifact classes and the individual ice voids. Any combination can be
present at a pixel.

**Any zoom.** Training covers 0.25 um/px (a 40x scan) to 8 um/px with random zooms in between. On a slide, zooms
finer than the scan allows are left out. `configs/taxonomy.yaml` says at which zooms each artifact can be
recognised; outside that range it is unknown in training and has no say on the slide.

**Combining the zooms.** For each class a logistic model weighs the answers at the available zooms, with weights
that cannot be negative, learned on test canvases.

**What is new and what is not.** Encoder, decoder, conditioning, multi-scale context, averaging of weights and
the losses are all known techniques. No claim of novelty rests on them.

## Training pictures

Artifacts are drawn once into a canvas four views in size. Three close views are cut from it, and the wide view
shows the whole of it in its real surroundings. So all views agree on what is there, and the network can learn
to use one for the other. A quarter of the close views get no wider answer, so it can do without.

**Drawn so that they can be seen.** Staining defects are strong enough to notice. Compression squeezes tissue
instead of only moving it. If a drawing changed the picture by less than three grey levels, its label is unknown.

**Labels.** Present, absent or unknown, per class and pixel. Unknown is used where the zoom cannot show the class,
under opaque material, where the two ice rules disagree, where the source tissue is suspiciously dark, clear or
ink-coloured, and where an earlier model believes it sees something on the untouched slide. That model can take a
claim away and never adds one.

**Measured on real tissue** (`frozenqc label-maps`). Ice at 1 um/px, folds as long, narrow, dense strips, and coloured
marking ink by its hue, which stained tissue never has. Under real ink nothing is a fold, and everything else that
describes the tissue is unknown. A quarter of the wider canvases are placed on ink where there is any, 30% on measured
folds, and 12% where the earlier model saw a fold in tissue that is not even dark.

**Heavily damaged slides.** 59 slides on which nothing can be drawn join with what is measured on them.

## Learning

* Cross-entropy with square-root inverse-frequency weights, plus an overlap term, over known pixels only.
* The overlap term weighs misses against false marks per class (`missWeights`): misses cost more for folds, tears
  and compression, false marks for fragmentation and single voids.
* How often each artifact is drawn follows how hard it is (`drawWeights`).
* A running average of the network is kept. It is scored, saved, and gives the wide answers during training.
* Where nothing is labelled, the network is asked for the same answer as that average when the colours are changed a
  little. This teaches steadiness, not facts.
* Optionally a finished model takes part as a teacher (`teacher`): its answers are learned along with the labels, with
  a weight that falls to a quarter. This gives a larger network a head start that weights of another shape cannot.
* The cut-off for folds is set afterwards on folds measured in validation patients (`frozenqc tune-cuts`), because one
  learned on drawn folds was wrong for real ones. All combinations of zooms are shifted by the same amount.

## Whole slides

1. The section is found at 8 um/px from any trace of material above glass, so tissue thinned to a lace by
   ice stays in. Ink is included and a 100 um margin kept.
2. Views run from the widest to the closest, each hearing from the one before. The closest walks the slide row by
   row, and finished rows are combined with the wide answers.
3. Statements about tissue under ink or debris are withdrawn. Findings too small to be what
   they claim are dropped (`shapes.py`).
4. Masks are written at 2 um/px by default. Each mask pixel maps to slide coordinates by one factor, stored in
   `summary.json`.

## Uncertainty

The uncertainty map is the largest binary entropy of the combined probabilities; pixels above `reviewEntropy`
are counted as needing manual review. It is calibrated on drawn artifacts and does not capture what the
network has never seen.
