# Research gap

> What scientifically meaningful segmentation problem remains insufficiently addressed specifically in
> multi-organ frozen histopathology?

**Working answer.** Nobody appears to have shown that freezing damage can be segmented and told apart
from tissue that merely looks sparse. The published tools examined here have no class for it, and
the papers that mention ice crystals translate the image instead of marking the damage.

This rests on a first-pass review with several sources only partly read (`LITERATURE_REVIEW.md`).
It is a hypothesis about the literature until the systematic search is done.

## Two technical problems behind it

1. **The target is ill-defined, and that has a measurable part and a judged part.** The clear spaces ice
   leaves are visible structures that can be measured. The *territory* a reader would call damaged is a
   judgement. Labels that merge the two teach a network to flag anything pale.
2. **Artifacts coincide, and current outputs cannot say so.** GrandQC and BigpictureQC store one label
   per pixel. A fold through ice-damaged tissue must be called one or the other.

## What is not a gap

* More classes. Fifteen instead of six is not a contribution.
* A context branch beside a high-resolution branch (HookNet).
* A pathology encoder with a decoder.
* Multi-label output as such; it is ordinary outside this field. What would be new is evidence, on real
  overlapping annotations, that it changes what quality control gets right.

## What would have to be shown

| Claim | Evidence needed | Available today |
| --- | --- | --- |
| Freezing damage can be segmented | Pathologist masks, patient-disjoint | No |
| It is told apart from sparse, oedematous and fatty tissue | The same, with those tissues labelled as negatives | No |
| It holds across organs | Frozen slides of other organs | No (brain only) |
| Overlap matters | Masks drawn independently per class | No |
