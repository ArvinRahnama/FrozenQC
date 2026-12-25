# FrozenQC

Finds preparation and scanning artifacts in frozen-section H&E slides and writes **a separate mask for
each kind**, so a fold through ice-damaged tissue is reported as both.

> **Research code, not validated.** No pathologist has annotated these slides yet, so there is no
> accuracy figure for real artifacts. In first checks by eye the ice and
> fold masks follow what can be seen. Most other classes have not been checked on real artifacts. Read [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md) first.

Classes: ice-crystal damage, fold, tear, fragmentation, chatter, compression, out of focus, air bubble,
dark spot, foreign object, marking dye, pooled blood, staining defect. Individual ice voids are outlined
as well. Definitions are in [`configs/taxonomy.yaml`](configs/taxonomy.yaml).

## Install

Python 3.11 or newer. Install the PyTorch build for your CUDA version first, then:

```bash
pip install -e ".[dev]"
cp configs/paths.example.yaml configs/paths.local.yaml   # then enter where your slides are
frozenqc info
```

Put slides in `dataset/`, or enter other folders. Slides are never changed.

Slides scanned at any magnification from 40x down to about 5x are read. Every spot is looked at close up and
from afar, and the answers are combined; see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Use

```bash
frozenqc predict --model checkpoints/multilabel/<run> --slide TCGA-02-0001-01C-01-BS1
frozenqc predict --model checkpoints/multilabel/<run> --slide path/to/slide.svs
```

Results are in `outputs/predictions/<run>/<slide>/`:

| File | Content |
| --- | --- |
| `masks/<class>.png` | One black-and-white mask per artifact found |
| `masks/iceVoid.png`, `masks/section.png` | Single ice voids; the tissue areas are measured in |
| `panels.jpg` | Each artifact on its own |
| `overlay.jpg` | All artifacts together, with a legend |
| `uncertainty.png` | Where the model is unsure |
| `regions.geojson` | Outlines in slide coordinates, for QuPath |
| `summary.json` | Area and share of tissue per class |

`slides.csv` one level up has one row per slide.

## Train

```bash
frozenqc import-prior       # optional: reuse results of the earlier project
frozenqc mine               # find tissue that artifacts can be drawn into
frozenqc label-maps         # measure ice, folds and coloured ink on real tissue
frozenqc train              # --resume continues an interrupted run
frozenqc tune-cuts --model checkpoints/multilabel/<run>   # set the cut-off for folds on real folds
frozenqc evaluate --model checkpoints/multilabel/<run>
```

Settings are in `configs/default.yaml`; change one with `--set multilabel.epochs=10` before the command.

## More slides and annotations

`frozenqc gdc-select` and `gdc-download` fetch frozen slides of other organs from the NIH Genomic Data
Commons with the NIH's own tool; [`docs/DATASET_PLAN.md`](docs/DATASET_PLAN.md) says which and why.
`frozenqc annotate-export` writes a page for marking artifacts in a browser. Both are described
in [`docs/DATA_PROTOCOL.md`](docs/DATA_PROTOCOL.md).

## Documents

| | |
| --- | --- |
| [Progress](docs/PROGRESS.md) | What is done, what is next |
| [Dataset plan](docs/DATASET_PLAN.md) | Which slides come next, and what each is for |
| [Audit](docs/REPOSITORY_AUDIT.md) | What the data and code really contain |
| [Research plan](docs/RESEARCH_PLAN.md), [gap](docs/RESEARCH_GAP.md), [literature](docs/LITERATURE_REVIEW.md) | Why |
| [Model](docs/ARCHITECTURE.md), [data](docs/DATA_PROTOCOL.md), [evaluation](docs/EVALUATION_PROTOCOL.md) | How |
| [Experiments](docs/EXPERIMENT_MATRIX.md) | Pilots so far and what is planned |

## Tests

```bash
pytest
```

## Licences

GrandQC weights, used only for comparison and not included here, are CC BY-NC-SA 4.0.
TCGA slides are open access under the NIH GDC terms.
