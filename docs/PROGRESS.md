# Progress

Newest first. Update this file at the end of every working session.

## State

| | |
| --- | --- |
| Branch | `research/multilabel-frozenqc` |
| Works | Slides by address, locked split, multi-label training, whole-slide masks, annotation page, scoring against human labels |
| Usable today | Ice masks as a first draft for a person to correct |
| Not usable | Folds: real ones are missed. Other classes trained on drawn artifacts are unverified |
| Blocks everything else | **No human annotations** |

## Decisions needed

1. Who annotates, and is that person a pathologist?
2. May drawn artifacts train the model in this paper, given the later paper on synthetic generation?
3. Which organs to download, and how much disk to use?

## Log

### 23 December 2026, later

* Pilot P2: the void map and its link brought no benefit. The simpler model scored slightly better.
* Pilot P3: real folds are missed completely in spite of 0.89 Dice on drawn ones.
* Pilot P4: the inherited tissue detector hid the worst ice damage. Fixed here; the prior project still
  uses it.
* The two pilot models are in `checkpoints/multilabel/`, on this machine only.

### 23 December 2026

* Audited the prior project and the slides. One organ, no human masks.
* Copied the artifact detection code and confirmed that it reproduces the stored results.
* Locked 141 patients that no earlier work had examined.
* First literature pass. No published segmentation of freezing damage was found; the search is not
  complete.
* Pilot P1: defining ice by voids did not beat the density rule, and the graded tiles turned out too
  noisy to rank methods.
* Built the multi-label model, slide inference and their tests. A slide of 45,000 by 15,000 output
  pixels at 1 um/px took 45 s to segment at 2 um/px output, plus about 20 s to write.
* Changed the inherited annotation page so that test tiles are drawn at random and without suggested
  outlines.
