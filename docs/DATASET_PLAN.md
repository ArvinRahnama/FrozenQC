# Dataset plan

## Why more slides

The model has learned from one organ, the brain, and from the hospitals that sent brain tumours. Whether it works
elsewhere is unknown. More brain slides would not answer that; 1,097 are already here. So every stage below adds
something the dataset lacks, and takes few patients from many places instead of many from one.

## What the NIH offers

Counted on the Genomic Data Commons (GDC) on 23 December 2026, open access, no application needed.

| Source | Frozen slides | Patients | Note |
| --- | --- | --- | --- |
| TCGA, 32 cancer types | 18,425 | 11,016 | 720 site codes; GBM is the part used so far |
| HCMI, Human Cancer Models Initiative | 712 | 331 | Another programme, collected years later |
| CDDP_EAGLE | 31 | 31 | Lung only; held in reserve |
| CGCI | unclear | | The portal does not say for most how the tissue was kept, so not used |
| ALCHEMIST, CCG-CUPP | none | | Fixed in formalin, not frozen |

None of them comes with artifact marks.

## Stages

| Stage | What | Slides | Size | What it is for |
| --- | --- | --- | --- | --- |
| 1 | 10 organs, 15 patients each | 150 | 35 GB | First step beyond the brain. 7 organs to learn from, 3 only for testing |
| 2 | The other 21 TCGA cancer types, 15 patients each, 269 sites | 315 | 81 GB | Every TCGA cancer type is then covered. 18 to learn from, 3 only for testing |
| 3 | HCMI, one slide each from 120 patients | 120 | 39 GB | **Never trained on.** The outside test, and the slides worth marking by hand |
| 4 | 15 or 16 more patients for each of the 25 cancer types to learn from, sites not used yet first | 381 | 90 GB | A bigger training set |

Together: 966 slides of 966 patients from 605 site codes, 246 GB. With the brain slides the dataset then has 2,063 slides.
The lists are in `outputs/gdc/` and its folders `stage2` to `stage4`; the choice is random with a fixed seed, one slide
per patient, sites visited in turn.

## Who learns and who tests

* **Organs kept for testing only:** stomach, thyroid, ovary (stage 1) and uterus, head and neck, sarcoma
  (stage 2): 90 patients. Fixed before any of these slides was opened.
* **HCMI** is kept for testing as a whole. Its 16 brain tumours show whether the model depends on TCGA; its other
  organs show both at once.
* The locked brain test of 141 patients stays locked.
* A site code stands for a hospital *and* a study, so one hospital can have several. Before claiming that a hospital
  was never seen, codes have to be joined by hospital name with the GDC's table of source sites.

## Growing further

After stage 4 the disk is as full as it should get. TCGA has about 9,600 more patients outside the brain, some 2.2 TB, which
would need an external drive. Whether that is worth it can be measured: train the same network on brain only, with half of
the new training patients, and with all of them, and compare on the organs kept for testing. If the score still rises
from half to all by more than its uncertainty, get more; if not, more slides of the same kind are not what is missing.

## What slides cannot solve

Scores on real artifacts need people to mark them. Stage 3 supplies the slides: 60 of the 120, chosen at random, marked
with `frozenqc annotate-export` without seeing the model's answer, by a pathologist or someone trained by one.
Until then all scores rest on drawn and measured artifacts.

## Downloading

Slides are fetched complete with [gdc-client](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool), the NIH's own tool
(version 2.3, checksum compared with the one on its page), placed in `tools/gdc-client/`.

```
frozenqc gdc-download --root dataset --window 00:00-05:00 \
    --manifest outputs/gdc/slides.csv outputs/gdc/stage2/slides.csv outputs/gdc/stage3/slides.csv outputs/gdc/stage4/slides.csv
```

An unfinished slide waits in `cache/gdc-client/` and is continued the next night. A slide enters the dataset only
when it is complete and its checksum is right, as `dataset/<file id>/<slide>.svs`, the layout of the brain slides. The cancer type
follows from the site code in the name (`configs/site_projects.json`). Downloading stops when 100 GB of the disk are left (`--keep-free-gb`).

Between 1 and 4 MB/s were measured here, 18 to 72 GB a night, so all four stages take 4 to 14 nights.
