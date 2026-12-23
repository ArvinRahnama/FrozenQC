# Model

## Output

For a tile of 512 px at 0.5 um/px the network returns 14 independent maps: 13 artifact classes and the
individual ice voids. Each has its own sigmoid, threshold and temperature, so any combination of classes
can be present at a pixel.

## Structure

```
tile -> encoder (EfficientNet-B0) -> U-Net decoder -> features
features -> 13 artifact maps ------------------------------> ice + correction -> 13 maps
features -> void map -> frequency within 30 and 60 um -> correction                 1 map
                        (no gradient back)
```

**Why a void map.** Low staining is ambiguous; a sharply rimmed clear space is not. The void map has a
target that can be measured and that a person can check at a glance.

**Why the link goes one way.** The ice field is a judgement with unsettled labels. If its gradient reached
the void map, voids would bend towards whatever the field labels say and stop being evidence.

**What is new and what is not.** Encoder, decoder, sigmoid outputs and the loss are standard. The
candidate contribution is separating the measurable void from the judged field and conditioning one on
the other. The first pilot found **no benefit** (P2 in `EXPERIMENT_MATRIX.md`), so it is a hypothesis, not a
result.

`multilabel.voidHead` and `multilabel.voidCoupling` switch the two parts off for ablation.

## Loss

Per class, over known pixels only: cross-entropy with square-root inverse-frequency weights (at most 10)
plus Dice for classes that occur in the batch. Classes are averaged equally. The void map counts half.

## Whole slides

1. The section is found at 8 um/px from any trace of material above glass, so tissue thinned to a lace by
   ice stays in. Ink is included and a 100 um margin kept, so marked areas and debris at the edge are examined.
2. Tiles overlap by 25% and are blended with a cosine window. Only one tile height is held on the GPU.
3. Masks are written at 2 um/px by default. Regions under 400 um2 are dropped, except voids. Classes that
   describe the tissue are cut to the tissue.
4. Each mask pixel maps to slide coordinates by one factor, stored in `summary.json`.

## Uncertainty

One temperature per class is fitted on validation tiles. The uncertainty map is the largest binary
entropy over the classes; pixels above `reviewEntropy` are counted as needing manual review. This is
calibrated confidence from one network. It does not capture what the network has never seen; an
ensemble over seeds is planned for the final comparison.
