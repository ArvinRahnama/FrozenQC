# Literature review

Searched 23 December 2026. "Read" says how much of each source was actually read; a claim is only as
strong as that column. Nothing here is quoted from memory. `RELATED_WORK_MATRIX.csv` has the details.

## Artifact detection and quality control

| Work | Classes | Output | Frozen sections | Read |
| --- | --- | --- | --- | --- |
| GrandQC, Weng et al., Nat Commun 2024, [10.1038/s41467-024-54769-y](https://doi.org/10.1038/s41467-024-54769-y) | Fold, dark spot or foreign object, pen, bubble or slide edge, out of focus | One label per pixel | Not mentioned in the text read | First 40% of the article; code page |
| BigpictureQC, D'Amato et al., BMC Medicine 2026, [10.1186/s12916-026-05257-1](https://doi.org/10.1186/s12916-026-05257-1) | Fold, bubble, dust, pen, ink, out of focus | "Each pixel holds one label" | Not mentioned on the pages read | Weights and code pages, **not the article** |
| Smit et al., MIDL 2021 | Six artifact types | Multi-class segmentation | Not stated | Abstract |
| Patil et al., 2025, [arXiv 2410.03289](https://arxiv.org/abs/2410.03289) | Blur (8 levels), fold, pen; tissue types | Separate models | Not mentioned; all 11,666 TCGA slides on the portal were processed | Full text |
| HistoQC, Janowczyk et al., JCO CCI 2019, [10.1200/CCI.18.00157](https://doi.org/10.1200/CCI.18.00157) | Image metrics, pen, blur | Rules and small classifiers | Not checked | Search summary |
| HistoART, Kahaki et al., 2025, [arXiv 2507.00044](https://arxiv.org/abs/2507.00044) | Fold, blur, bubble, damage, marker, blood | Patch classification | No mention found in the full text | Abstract; full text searched |
| Jurgas et al., 2024, [arXiv 2406.11538](https://arxiv.org/abs/2406.11538) | Air, dust, tissue, ink, marker, focus | Patch classification with blended artifacts | Not mentioned | Full text |
| HistoArtifacts, Kanwal et al., 2024, [arXiv 2403.07743](https://arxiv.org/abs/2403.07743) | Blur, blood, bubble, fold, damage | Mixture of binary experts | Not checked | Search summary |
| SlideInspect, Scotto et al., Int J Imaging Syst Technol 2026 | Not established | Pixel masks and a slide rating | Not established | Search summary; article not reachable |
| iQC, medRxiv 2023 | Not established | Not established | Not established | Not read (file too large) |
| Moutselos and Maglogiannis, J Imaging Inform Med 2026, [10.1007/s10278-026-02577-9](https://doi.org/10.1007/s10278-026-02577-9) | Re-evaluates a published detector | -- | Three frozen slides noted as unprocessed | Abstract; full text searched |

## Frozen sections

| Work | Relevance | Masks of freezing damage |
| --- | --- | --- |
| Ozyoruk et al., 2021 preprint, [arXiv 2107.11786](https://arxiv.org/abs/2107.11786) | Translates frozen brain and lung TCGA slides to FFPE style; names ice crystals, compression and cutting artifacts | No |
| Wang et al., Appl Opt 2026, [10.1364/AO.608548](https://doi.org/10.1364/AO.608548) | Virtual re-staining to remove ice-crystal artifacts, five tissue types | None mentioned in the abstract |
| Thaeter et al., 2026, [arXiv 2602.08652](https://arxiv.org/abs/2602.08652) | Classifies frozen against FFPE from thumbnails | No |
| Wahid et al., BMC Methods 2024, [10.1186/s44330-024-00017-0](https://doi.org/10.1186/s44330-024-00017-0) | Measures ice-crystal area in rat muscle by manual thresholding | Threshold only, not H&E |

## Methods this project builds on

* **Wide context with fine detail:** HookNet, van Rijthoven et al., [arXiv 2006.12230](https://arxiv.org/abs/2006.12230),
  already joins a low-resolution context branch to a high-resolution one. Doing the same is not new.
* **Pathology encoders for dense prediction:** Chen et al., 2026, [arXiv 2602.03887](https://arxiv.org/abs/2602.03887),
  compared 17 encoders on 18 datasets. They conclude that performance is "primarily driven by input
  resolution and convolutional inductive biases", that smaller models often match larger ones, and
  that a convolutional adapter was often the best way to use such encoders. No artifact dataset was
  included.
* **Small benchmarks mislead:** Moutselos and Maglogiannis found 4 of 24 slides carrying 70% of the
  scored pixels, an effective sample of 6.2 slides. This is why patients are the unit of uncertainty here.

## Still to be read before any novelty claim

The BigpictureQC and SlideInspect articles, iQC, the rest of GrandQC and its supplement, and a
systematic PubMed and Scopus search with recorded queries. This review is a first pass, not that search.
