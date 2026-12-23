# Research plan

## Hypotheses

Each can fail. "Testable" says what stands in the way today.

| | Hypothesis | Test | Testable today |
| --- | --- | --- | --- |
| H1 | Seeing a wider area improves artifacts whose size exceeds one tile | Single scale against context fusion, per class, by artifact size | Only on drawn artifacts |
| H2 | Independent masks represent coinciding artifacts better than one label per pixel | Same network, both outputs, scored inside real overlaps | No: needs masks drawn per class |
| H3 | Tying the ice output to measured voids reduces false alarms on sparse tissue | With and without the link, on ice against sparse, oedematous and fatty tissue | Partly: gross effect on graded tiles |
| H4 | A model for frozen tissue holds on unseen organs and sites | Hold out whole organs and sites | Sites in part; organs no |
| H5 | Calibrated uncertainty finds the pixels that are wrong | Risk against coverage on human labels | Only on drawn artifacts |

## Candidate approaches

| | A. Multi-label network, one scale | B. A + void head and link | C. B + context branch, or a pathology encoder |
| --- | --- | --- | --- |
| Idea | One output per class, unknown pixels ignored | Also outlines individual ice voids; the ice output sees how frequent they are | Adds a wide low-resolution view, or replaces the encoder |
| Problem addressed | Coinciding artifacts | Ice against tissue that is only pale or sparse | Artifacts larger than a tile |
| Novelty | None claimed | The separation of measurable voids from the judged field appears new here; **unproven** | Low: HookNet and encoder adapters exist |
| Feasibility on 8 GB | Yes, about 6 M parameters | Yes, almost no extra cost | Context: yes. Large encoders: frozen only |
| Main risk | Drawn artifacts do not transfer | Voids also occur in fat, vessels and microcysts | Drawing an artifact into the centre of a wide view leaves a visible seam the network can cheat on |
| Needs | Masks to evaluate | Masks, plus labelled confounders | Generators that draw on the wide view first |

**First recommendation: B**, built on A so that every part can be switched off.

**After the pilots of 23 December 2026: A, then real labels, then context.** B brought no benefit (P2), so A
is the working model and B a hypothesis to test again on human labels. Real folds were missed
completely (P3), and a wide fold band may simply not fit in a tile, which is the first concrete reason to try
the context branch in C. Its known obstacle stands: context tiles need artifacts drawn consistently at both
scales, or the seam gives the answer away. Tiles with real, hand-marked artifacts do not have that problem.

## Scope boundary with later papers

Drawn artifacts are used here as ordinary training augmentation, inherited from the prior project.
They are not presented as a contribution. If the paper on synthetic generation is to claim these same
generators as new, one of the two papers has to give them up; this has to be settled before writing.
