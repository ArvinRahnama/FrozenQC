# Data protocol

## Slides

Slides are in `dataset/<file id>/<slide>.svs`, which is not committed. The 1,097 TCGA-GBM slides were copied from the prior
project on 23 December 2026 and compared byte for byte. Other folders can be added in
`configs/paths.local.yaml`. A missing folder or a duplicated slide stops the program. Only frozen sections
(`TS`, `BS`, `MS`) are indexed.

## Label sources

| Provenance | Meaning | Trains | Tests |
| --- | --- | :-: | :-: |
| `expert` | Drawn or confirmed by a pathologist | yes | yes |
| `reviewed` | Drawn or confirmed by another person | yes | yes, named as such |
| `assisted` | Automated reading | weakly | no |
| `synthetic` | Drawn into real tissue by the program | yes | no |
| `rule` | Output of an image rule | yes | no |
| `model` | Another model's prediction | only to withdraw a claim | no |

The multi-label model is trained on `synthetic` labels and, for ice, folds and coloured ink, also on `rule` labels
measured on real tissue. The 57 inherited
`assisted` regions are kept but not used by it.

## Three-valued labels

For each class a pixel is present, absent or unknown. Unknown pixels enter neither loss nor score.

| Situation | Treated as unknown |
| --- | --- |
| Under ink, dark deposits or debris | Every class that describes the tissue beneath |
| The two ice rules disagree | Ice |
| Inside a fold | Ice that was labelled below it, and single voids |
| Clear areas wider than 70 um in the source tile | Tear, fragmentation, ice |
| Out of focus | Single voids |
| Outside a hand-drawn region | Everything |
| The zoom cannot show the class | That class |
| Much darker than the rest of the view | Fold, dark spot, debris, blood, staining, dye |
| Dark on the overview, but no long strip, unless it is as red as blood | Fold |
| Under measured coloured ink | Everything that describes the tissue, except folds, which count as absent |
| Ink-coloured, but not certain: almost black, pale or very narrow | Ink, dark spot, debris and everything that describes the tissue |

When folds and ink are scored on real slides, a rim of 32 um around measured ink is left out as well.

## What counts as ice (draft, to be agreed with the pathologist)

* **Void:** a clear space at least 5 um wide and at most 70 um across, with a clear step in density at
  its rim. A measurable structure.
* **Field:** the territory in which such voids are frequent. A judgement.

Questions the pathologist has to settle before marking starts:

1. How many voids, and how close together, make a field?
2. Is the tissue between the voids part of it?
3. How are fat, vessels, microcystic change and oedema told apart from ice, and is "cannot tell" allowed?
4. When does fragmentation begin?

## Annotating

1. `frozenqc annotate-export --arm lockedTest --slides 20 --tiles 5` writes one page with 100 tiles.
   It opens in any browser and works offline.
2. Tiles are drawn at random over the tissue, one slide per patient, visiting sites in turn. No outline
   is suggested, because a suggestion would favour the rule that made it. `--assisted` pre-draws
   outlines and is refused for anything but training tiles.
3. Mark every artifact present, each as its own region. Regions may overlap. Mark intact tissue too:
   anything unmarked is unknown, not absent.
4. `frozenqc annotate-import FILE --annotator NAME --provenance expert`
5. A second reader marks at least 20 of the tiles independently. How far two people agree is the
   ceiling for any model.

Repeat with `--arm validation` for tiles that may be used to choose thresholds.

## More organs

Chosen on 23 December 2026: 150 slides, 35 GB, one per patient, from ten organs with 15 source sites each:
breast (BRCA), kidney (KIRC), lung (LUAD), liver (LIHC), colon (COAD), prostate (PRAD), thyroid (THCA), skin
(SKCM), stomach (STAD) and ovary (OV). Several have natural holes that could be mistaken for ice: fat, air
spaces, tubules, follicles. Melanin in skin is a test for dark spots.

This is stage 1 of the [dataset plan](DATASET_PLAN.md), which goes on to every TCGA cancer type and to an outside test.

```bash
frozenqc gdc-select --projects TCGA-BRCA TCGA-KIRC ... --patients 15 --max-gb 60
frozenqc gdc-download --root dataset --window 23:30-04:30
```

Complete slides are fetched with gdc-client, the tool the NIH provides. With `--window` the download keeps to those
hours, pauses, and continues the next night. Files are checked against the portal's checksum.

`scripts/schedule_download.ps1` sets this up as a nightly Windows task. The task looks for the project by itself, so the
project folder may be renamed. After moving it to another place, run the script again.

Once the slides are there:

```bash
# writes configs/splits/cohort_v2.json
frozenqc split-extend --hold-out TCGA-STAD TCGA-THCA TCGA-OV TCGA-UCEC TCGA-HNSC TCGA-SARC HCMI-CMDC
frozenqc mine          # finds tissue to draw artifacts into
frozenqc label-maps    # ice, folds and coloured ink, measured on real tissue
frozenqc train
frozenqc tune-cuts --model checkpoints/multilabel/<run>
```

Stomach, thyroid and ovary were chosen for the held-out organs before any of their slides was looked at.
Nobody already assigned changes arm.
