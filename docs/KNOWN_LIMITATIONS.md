# Known limitations

Ordered by how much they restrict what may be claimed.

1. **There is no human ground truth.** No person has drawn a mask on these slides. Until that changes,
   no accuracy on real artifacts can be reported for this model, the baseline or any rule.
2. **The model misses real folds.** It scores 0.89 Dice on drawn folds and found none of the real ones on
   three slides checked by eye (pilot P3). The other classes trained only on drawn artifacts must be
   assumed to fail the same way until shown otherwise. Ice is different, because its labels are measured
   on real tissue.
3. **Training relies on drawn artifacts.** For 12 of the 13 classes, drawn artifacts are the only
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
   thresholds and temperatures are chosen on the same tiles.
9. **Undrawn defects count as absent.** A real fold in a source tile that the screening missed is
   taught as "no fold". Only the ice labels, wide gaps and areas under ink are protected from this.
10. **Pooled blood may be haemorrhage**, which is pathology and not a preparation fault. It is reported
   as a finding.
11. **Source site is a proxy.** It names the contributing institution, not the laboratory that cut the
    section or the scanner.
12. **TCGA frozen sections are not intraoperative ones.** They were cut to check banked tissue. Results
    do not carry over to the operating theatre without a separate study.
13. **Slides coarser than about 0.6 um/px are refused.** Ice voids cannot be seen in them.
14. **The download command is untested against the live portal**, which this network cannot reach. Its
    selection, resume and checksum logic is covered by tests with a stand-in server.
