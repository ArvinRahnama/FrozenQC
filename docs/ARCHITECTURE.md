# Model

## Seeing wide and close

One network looks at a slide at several zooms, and the answers are combined for every spot.

| View | Resolution | One view covers | Shows best |
| --- | ---: | ---: | --- |
| Close | 0.5 um/px | 0.26 mm | Single ice voids, focus, fine cracks |
| Middle | 2 um/px | 1 mm | Fields of damage, tears, debris |
| Wide | 4 um/px | 2 mm | Folds, dye |
| Widest | 8 um/px | 4 mm | Large folds, dye, staining, large tears |

**Any zoom.** The network is trained on views from 0.25 um/px (a 40x scan) to 8 um/px, with random zooms in
between, and is told the zoom of each view. A single picture at any of these zooms can be segmented by itself.
On a slide, zooms finer than the scan allows are left out, so a slide scanned at 2 um/px is still read, from
the middle and wide views. `multilabel.zooms` chooses the zooms that are combined.

**What a view cannot show is not asked of it.** `configs/taxonomy.yaml` gives the range of zooms in which each
artifact can be recognised. Outside it the class is unknown in training and has no say on the slide.

## Output

Every view returns 14 independent maps: 13 artifact classes and the individual ice voids. Each has its own
sigmoid and threshold, so any combination of classes can be present at a pixel.

## Structure

```
view + zoom -> encoder (EfficientNet-B0) -> U-Net decoder -> 13 artifact maps + void map
                     ^ zoom scales and shifts      ^
close, middle and wide answers -> weights per class -> one probability per class and pixel
```

The zoom enters twice, at the deepest features and at the decoder's output, and starts without effect.

**Combining the zooms.** For each class a logistic model weighs the answers at the available zooms. Weights
cannot be negative. They are learned on 2 mm canvases of validation tissue in which artifacts are drawn once
and then viewed at every zoom, so all views agree on what is there. Separate weights are learned for slides
that lack the closest zooms.

An earlier version fed the frequency of voids into the ice output. It brought no benefit (pilot P2) and was
removed. The void map is kept because outlining single voids is useful in itself.

**What is new and what is not.** Encoder, decoder, zoom conditioning, multi-scale fusion and the loss are all
known techniques. No claim of novelty rests on them.

## Labels in wide views

A wide view nearly always contains real folds, tears or ink that nobody has labelled. Calling them absent would
teach that they are normal. Three checks mark them unknown instead: tissue much darker than the rest of the
view, clear gaps inside the section, and ink-coloured areas.

Two artifacts are also labelled on real tissue, from maps measured beforehand (`frozenqc label-maps`). Ice is
measured at 1 um/px, because single voids vanish in wide views. Folds are measured on the overview as long,
narrow, dense strips; anything dark that is not clearly a strip stays unknown.

## Loss

Per class, over known pixels only: cross-entropy with square-root inverse-frequency weights (at most 10)
plus Dice for classes that occur in the batch. Classes are averaged equally. The void map counts half.

## Whole slides

1. The section is found at 8 um/px from any trace of material above glass, so tissue thinned to a lace by
   ice stays in. Ink is included and a 100 um margin kept, so marked areas and debris at the edge are examined.
2. Wide and middle views run first and are kept as small maps. The close view then walks the slide row by row
   and each finished row is combined with them. Tiles overlap by 25%.
3. Masks are written at 2 um/px by default. Regions under 400 um2 are dropped, except voids. Classes that
   describe the tissue are cut to the tissue, and withdrawn where ink or debris covers it.
4. Each mask pixel maps to slide coordinates by one factor, stored in `summary.json`.

## Uncertainty

The uncertainty map is the largest binary entropy of the combined probabilities; pixels above `reviewEntropy`
are counted as needing manual review. It is calibrated on drawn artifacts and does not capture what the
network has never seen. An ensemble over seeds is planned for the final comparison.
