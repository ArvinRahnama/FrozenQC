# Data protocol

## Slides

Slides are listed by address in `configs/paths.local.yaml`, which is not committed. A missing drive or a
duplicated slide stops the program. Only frozen sections (`TS`, `BS`, `MS`) are indexed.

## Label sources

| Provenance | Meaning | Trains | Tests |
| --- | --- | :-: | :-: |
| `expert` | Drawn or confirmed by a pathologist | yes | yes |
| `reviewed` | Drawn or confirmed by another person | yes | yes, named as such |
| `assisted` | Automated reading | weakly | no |
| `synthetic` | Drawn into real tissue by the program | yes | no |
| `rule` | Output of an image rule | yes | no |
| `model` | Another model's prediction | no | no |

The multi-label model is trained on `synthetic` labels and, for ice, `rule` labels. The 57 inherited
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

## Adding organs

```bash
frozenqc gdc-select --projects TCGA-KIRC TCGA-LUAD TCGA-COAD TCGA-BRCA TCGA-LIHC --patients 20 --max-gb 60
frozenqc gdc-download --root D:/slides/tcga-frozen
```

One slide per patient is chosen, spread over source sites, within the size limit. Downloads resume and
are checked against the portal's checksum. Afterwards add the folder to `configs/paths.local.yaml`, and
make a new split version before anything is trained on the new patients.
