# Implementation plan

| Phase | Content | State |
| --- | --- | --- |
| 0 Audit | Repository, slides, labels, compute | Done |
| 1 Research | First literature pass, hypotheses, candidates | First pass done; systematic search open |
| 2 Infrastructure | Slides by address, locked split, multi-label targets, metrics, slide inference, tests | Done |
| 3 Baselines | Density rule and single-label network reproduced; GrandQC weights imported | GrandQC scoring open |
| 4 Pilots | Ice definition (P1), void map and link (P2), real folds (P3), tissue mask (P4) | Done; see `EXPERIMENT_MATRIX.md` |
| -- | **Human annotation of real tiles** | **Not started; blocks phases 5 to 8** |
| 5 Architecture | Freeze the design on validation evidence | Open |
| 6 Full experiments | Three or more seeds, ablations, baselines | Open |
| 7 Locked evaluation | One reading of `lockedTest` | Open |
| 8 Analysis | Statistics, calibration, failures, cost | Code exists for intervals and calibration |
| 9 Publication | Figures, tables, manuscript | Open |

## Code map

| Path | Content |
| --- | --- |
| `configs/taxonomy.yaml` | The 13 classes: definition, family, encoding, confounders |
| `configs/splits/cohort_v1.json` | Patient split with fingerprint |
| `src/frozenqc/multilabel/voids.py` | Measuring ice voids |
| `src/frozenqc/multilabel/foldmaps.py`, `inkmaps.py` | Measuring folds and coloured ink on real slides |
| `src/frozenqc/multilabel/realcuts.py` | Setting the cut-off for folds on real ones |
| `src/frozenqc/multilabel/targets.py` | Labels: present, absent or unknown per class |
| `src/frozenqc/multilabel/model.py`, `losses.py`, `train.py` | The model and its training |
| `src/frozenqc/multilabel/metrics.py` | Dice, average precision, calibration, patient intervals |
| `src/frozenqc/multilabel/infer.py`, `report.py` | Whole slides to separate masks |
| `src/frozenqc/data/gdc.py` | Choosing and downloading more frozen slides |
| `src/frozenqc/artifactseg/`, `artifact/` | The inherited baseline and reference detectors |

## Next steps, in order

1. Annotate real tiles by hand: `frozenqc annotate-export --arm lockedTest`, then a second set from
   `validation` for tuning. Two readers on a shared subset, to measure how far people agree.
2. Settle the ice definition in writing with the pathologist before the first tile is marked.
3. Add organs. Suggested first: kidney, lung, colon, breast, liver, 20 patients each. Fatty breast
   tissue and kidney tubules are the hardest tests of ice against natural holes.
4. Make split version 2 with whole organs held out, before anything is trained on them.
5. Score GrandQC and BigpictureQC on the shared classes.
