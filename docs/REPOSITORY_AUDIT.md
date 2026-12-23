# Repository and data audit

Date: 23 December 2026. Every statement under "Verified" was read from files or measured on this
machine. Anything else is marked as an assumption or as unknown.

## 1. Repositories

| Item | Verified state |
| --- | --- |
| FrozenQC remote | Existed and was empty. Work happens on the branch `research/multilabel-frozenqc`; no `main` was created or changed. |
| Prior project | A study predicting MGMT methylation from TCGA-GBM frozen sections. Its artifact detection lives in `src/mgmt/artifactseg` (single-label network and synthetic generators), `artifact` (GrandQC and a density rule) and `artifactunified` (a merge of the two for that study). |
| Taken over | `artifactseg`, the reference detectors, and the slide, tissue and training helpers they need: 73 modules, about 16,300 lines. |
| Left behind | Everything about methylation, feature extraction and slide-level prediction, the tile-rejection policy, and `artifactunified`, whose purpose (merging two single-label maps) disappears with one mask per class. |
| Prior project afterwards | Read only. Nothing in it was changed. |

**The copy behaves like the original.** On the 120 stored benchmark tiles the density rule gives
identical areas, and the network's differ by at most 0.0006 of a tile (mean 0.00002). 155 inherited
tests run on the copied code; 85 others were dropped because they test layers left behind.

## 2. Slides

Slides are read where they are and never copied.

| | Verified |
| --- | --- |
| Slides | 1,097 frozen sections, 158.6 GB, no FFPE slides |
| Patients | 556 |
| Section position | 582 bottom, 515 top |
| Source sites | 20 codes. The largest: 06 (270 slides), 02 (149), 12 (121) |
| **Organs** | **One. Every slide is TCGA-GBM (brain, glioblastoma).** |

**This contradicts the project brief**, which describes a multi-organ cohort. Multi-organ claims and
the unseen-organ experiment need further downloads. The GDC portal lists 18,425 open-access frozen
slides over 30 TCGA projects (queried 23 December 2026), among them BRCA 1,979, KIRC 1,654, OV 1,374,
LUSC 1,100, LUAD 1,067 and COAD 983. This network could not open a connection to the portal directly.

The prior project's notes report 20 slides scanned at 2.0 um/px. They cannot show ice voids at the
model's 0.5 um/px and are refused, not enlarged.

## 3. Annotations

This is the most important section of the audit.

| Source | What it is | What it can support |
| --- | --- | --- |
| Hand-drawn masks by a pathologist | **None exist** | -- |
| Hand-drawn masks by anyone | **None exist** | -- |
| 57 regions on 24 slides | Whole-tile calls by an automated reading: 26 dye, 15 intact tissue, 13 glass, 3 others. **None is ice.** | Weak training labels only |
| 23,000 mined tile positions | Places where artifacts can be drawn into real tissue | Training on drawn artifacts |
| 120 graded tiles, 37 patients | Share of each tile per class, estimated by three independent automated readings. No masks. | Detecting gross failure |

* The prior network was trained almost entirely on drawn artifacts. Its Dice of 0.925 is a score on
  drawn artifacts. It says nothing about accuracy on real ones.
* The inherited ice label is a rule ("few stained pixels nearby"). It cannot tell freezing from sparse,
  pale or oedematous tissue.
* **The 120 gradings are not reliable for ice.** Visual review found solid tissue without a single hole
  graded as 22% ice (tile 073) and shredded tissue graded as 0% (tiles 104 and 119). See pilot P1 in
  `EXPERIMENT_MATRIX.md`.
* In 17 of the 120 tiles two or more artifacts each cover over 5%, so co-occurrence is common enough
  to matter. Whether they overlap pixel by pixel is unknown, because no masks exist.

## 4. Split

`configs/splits/cohort_v1.json`, by patient, with a fingerprint that is checked on every read.

| Arm | Patients | Use |
| --- | ---: | --- |
| train | 196 | Fitting |
| validation | 57 | All choices |
| testInternal | 44 | Development test, known sites |
| testExternal | 41 | Development test, sites 32 and 76, absent from training |
| lockedTest | 141 (282 slides) | Never examined by any earlier rule, model or person in either project. Includes site 08, absent from training. |
| unused | 77 | Examined before, without a usable tile |

## 5. Compute

One laptop GPU (RTX 5070, 8 GB), 28 threads, 32 GB memory. Free disk: 529 GB on the slide drive and
541 GB on a second one. Loader processes cost about 2 GB of committed memory each on Windows, which
is the practical limit on training speed. Python 3.14, PyTorch 2.14 with CUDA 13.0.

## 6. Missing information

1. Who can annotate, and whether they are a pathologist.
2. Which organs to add, and how much disk to give them.
3. Whether drawn artifacts may be used for training in this paper (`KNOWN_LIMITATIONS.md`, item 2).
4. Scanner and preparation laboratory per slide. The TCGA source site is only a proxy.
