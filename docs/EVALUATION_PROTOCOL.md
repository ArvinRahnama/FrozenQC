# Evaluation protocol

## Rules

* The patient is the unit of analysis. Intervals resample patients, never pixels or tiles.
* Thresholds, temperatures, checkpoints and design are chosen on `validation` only.
* `lockedTest` is read once, with `--unlock-test`, after a commit that freezes model and protocol.
* A class that does not occur has no Dice. It is reported as not tested, not as 0 or 1.
* Every table says what the labels were: drawn, graded or human.

## Scores

Per class: Dice, IoU, precision, recall, specificity, average precision, calibration error and Brier
score, each with the number of patients showing the class. Dice has a 95% patient interval. Macro
averages cover tested classes only.

They are computed from one histogram of probabilities per patient and class, so every threshold can be
examined without running the model again.

Not implemented yet: boundary scores, region-level detection, risk against coverage, and paired tests
between models. They wait for human masks, without which they would measure drawn shapes.

## Test levels

| Level | Command | Supports |
| --- | --- | --- |
| Drawn artifacts | reported after `train` | "The network learned what it was shown" |
| Graded tiles | `evaluate --model DIR` | "It is not blind to real damage" |
| Human, development | `evaluate --model DIR --human validation` | Tuning |
| Human, held-out sites | `evaluate --model DIR --human testExternal` | Generalisation, during development |
| Human, locked | `evaluate --model DIR --human lockedTest --unlock-test` | The reported result |

## Final comparisons

Three seeds at least, five for the main one. Same patients and tiles for every model. Differences are
bootstrapped over patients in pairs and corrected with Holm's method within each family of comparisons.
GrandQC and BigpictureQC are compared only on classes they have; for ice they are reported as having no
such class, not as scoring zero.
