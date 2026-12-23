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

Running. The same network with and without them: 8 epochs of 3,000 tiles, started from the single-label
network's weights, one seed. The result goes here whichever way it falls.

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
