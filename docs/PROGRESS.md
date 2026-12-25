# Progress

Newest first. Update this file at the end of every working session.

## State

| | |
| --- | --- |
| Branch | `master` |
| Best model | `checkpoints/multilabel/unet-efficientnet-b0_3a577d73c1` (P10), on this machine only |
| Works | Any zoom from 0.25 to 8 um/px, one mask per artifact, annotation page, scoring against human labels |
| Usable today | Ice, fold and ink masks as a first draft for a person to correct |
| Next to try | Both networks together, each class weighted on validation patients; more rounds for the large one |
| Not verified | Classes learned from drawings only; see `KNOWN_LIMITATIONS.md` |
| Running | Nightly download of 966 slides, 23:30 to 04:30, Windows task "FrozenQC NIH download" |
| Blocks any accuracy claim | **No human annotations** |

## When the download is complete

`logs/gdc-download.log` then says "966 of 966 slides". Run in this order:

```bash
frozenqc split-extend --hold-out TCGA-STAD TCGA-THCA TCGA-OV TCGA-UCEC TCGA-HNSC TCGA-SARC HCMI-CMDC
frozenqc mine
frozenqc label-maps
frozenqc --set multilabel.initFrom=checkpoints/multilabel/<best model>/best.pt train
frozenqc tune-cuts --model checkpoints/multilabel/<new model>
```

## Decisions needed

1. Who annotates, and is that person a pathologist?
2. May drawn artifacts train the model in this paper, given the later paper on synthetic generation?

## Log

### 25 December 2026

* Scored on real slides, both models called green and blue ink a fold, and the cut-off for folds was wrong. Real ink is
  now measured and taught, and the cut-off is set on real folds (P10). This gives a new best model.
* The large network learned from the answers of the best small one as well as from the labels, to make up for the head
  start the small one had (P11). It is now slightly ahead on real folds and far behind on five drawn classes, so the
  small one stays the best model.
* The rule for folds took some vessels full of blood for folds (about 14 of 817 marks on 160 slides). Dark areas much
  redder than their surroundings now count as "no fold": on 150 slides 7 marked folds and 500 doubtful spots changed, by
  eye nearly all of them blood. No model has been trained with this yet. It takes effect with the next `label-maps`.
* The download tool is started afresh when nothing has arrived for a quarter of an hour.

### 24 December 2026

* Eight changes to the training and a larger network (EfficientNetV2-S with an attention decoder). Trained from
  scratch both networks were far worse, because the best model had started from the network of the prior project (P8).
* The comparison was repeated from the same start with a control run (P9). The changes bring no gain that can be
  shown, apart from compression, which is now drawn differently in training and test alike.
* Rules on the size and shape of findings took away true ones and were mostly removed.
* Wide slides overflowed a small graphics card. They are now combined in strips, with the same result in half the time.
* The download survives a broken connection and damaged slides. Nothing depends on the project folder's name any more.

### 23 December 2026, night

* Planned four stages of data, 966 slides, see `DATASET_PLAN.md`. All of them are queued; the download began at 23:30.
* Downloads now use gdc-client of the NIH. Tested with real slides: fetching, continuing after a stop, checksums.

### 23 December 2026, afternoon

* Copied the 1,097 slides into `dataset/` and compared them byte for byte.
* One network for every zoom, with close and wide views combined per artifact (P5). Real folds turned out to be
  visible in wide views only.
* Folds are now measured on real slides and learned from them. Real folds are found for the first time (P6).
* Loader processes replaced by threads: a run needs under 10 GB instead of 19 and leaves the machine usable.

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
