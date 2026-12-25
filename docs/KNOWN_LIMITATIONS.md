# Known limitations

Ordered by how much they restrict what may be claimed.

1. **There is no human ground truth.** No person has drawn a mask on these slides. Until that changes,
   no accuracy on real artifacts can be reported for this model, the baseline or any rule.
2. **Most classes are unverified on real artifacts.** Ice, folds and coloured ink are learned from real tissue and
   follow what can be seen, judged by eye on about a dozen slides. Focus was confirmed on one. The other nine classes
   were learned from drawings, and folds learned that way failed completely (pilots P3 and P5). Only vividly green and
   blue ink is measured. Other colours, and black, are known from drawings alone. Staining defects and
   compression are weak even on drawings.
3. **Training relies on drawn artifacts.** For 10 of the 13 classes, drawn artifacts are the only
   positive examples. The project brief reserves physics-informed synthetic generation for a later
   paper, so the two papers currently depend on the same generators. Decide this before writing.
4. **One organ.** All 1,097 slides are glioblastoma. "Multi-organ" describes the goal, not the data.
5. **The ice definition is unsettled.** Two image rules disagree on much of the tissue, and pilot P1
   could not show that either is better. In practice fields of many small holes are often left out. Where they disagree the label is "unknown", so the model is
   not trained on the boundary that matters most.
6. **Ice voids have look-alikes.** Fat cells, small vessels, microcystic change and shredded tissue also
   leave clear, sharply rimmed spaces. The void rule cannot tell them apart by itself.
7. **The 120 graded tiles are noisy.** They were read by automated graders and contain clear errors.
   They can expose a detector that finds nothing. They cannot rank two that work.
8. **Validation scores are optimistic twice over.** They are measured on drawn artifacts, and
   thresholds and temperatures are chosen on the same tiles. They also favour whichever model was trained on the
   same drawings as the test: compression went from 0.05 to 0.62 when both were drawn in a new way (pilot P9).
   A class drawn differently in training has to be left out of a comparison between models. Faults on real tissue
   can stay hidden: the test did not show that ink was taken for folds, nor that the cut-off for folds was wrong (P10).
9. **Undrawn defects count as absent.** A real fold in a source tile that the screening missed is
   taught as "no fold". Only the ice labels, wide gaps and areas under ink are protected from this.
10. **Pooled blood may be haemorrhage**, which is pathology and not a preparation fault. It is reported
   as a finding.
11. **Source site is a proxy.** It names the contributing institution, not the laboratory that cut the
    section or the scanner.
12. **TCGA frozen sections are not intraoperative ones.** They were cut to check banked tissue. Results
    do not carry over to the operating theatre without a separate study.
13. **Slides coarser than about 0.6 um/px are read without the close view.** Single ice voids cannot be
    outlined in them, and results are less certain.
