# AMP study materials

Release: **v9-revision-r2-2026-12-30** (Second Revision, *Briefings in Bioinformatics* `BIB-26-2683.R2`).
Article: **Separating reconstruction, generation and antibacterial activity in antimicrobial peptide design**.
Authors: **Hongsheng Wang, Zihan Zeng, Fei Wu, Feng Lin and Xingxu Huang**.

> **Second Revision Update (`v9-revision-r2-2026-12-30`):** Expands all primary neural/statistical models and KL-$\beta$/MSE-scaling/padding ablations to **$n = 10$ matched independent training seeds** (256 samples/terminal across every model; 160 Suite-1 runs + 183 Suite-2 runs; 320-run metric-redundancy PCA $\mathrm{PC1}+\mathrm{PC2}=96.02\%$, $d_{\mathrm{eff}}=1.514$), adds exact $2^{10}=1,024$-permutation two-sided paired sign-flip tests ($\min p = 0.001953$) with Holm–Bonferroni FWER ($p_{\mathrm{Holm}}$) and Benjamini–Hochberg FDR ($q_{\mathrm{BH}}$) multiplicity control, verifies strict **nested `train(3,120) -> val(223)`** hyperparameter selection with zero access to the untouched 222-peptide independent test set, standardizes validation-split checkpointing across all neural comparators (including GRU-VAE), profiles exact forward+backward FLOPs via PyTorch `FlopCounterMode` (standard VAE–DDPM `23.36 TFLOPs` vs `9.82–13.62 TFLOPs` for LSTM-matched/Transformer-LM) plus a **1,000+1,000-step compute-extended VAE–DDPM sensitivity control (`77.86 TFLOPs`)**, and completes the six-rule $\mathrm{OD}_{600}$ discordant-cell and control/replicate forensic audit. All prior `v7-2026-10-24` and `v8-revision-2026-11-26` artifacts and hashes remain 100% intact; run `python3 verify_r2.py` to verify all three releases (`v7` + `v8` + `v9`) offline using the Python standard library only.

- **R2 Revised Manuscript (Highlighted PDF):** [revision_r2/manuscript/main_highlighted.pdf](revision_r2/manuscript/main_highlighted.pdf)
- **R2 Revised Manuscript (Clean PDF):** [revision_r2/manuscript/main_clean.pdf](revision_r2/manuscript/main_clean.pdf)
- **R2 Revised Supplement (Highlighted PDF):** [revision_r2/manuscript/supplement_revised.pdf](revision_r2/manuscript/supplement_revised.pdf)
- **R2 Revised Supplement (Clean PDF):** [revision_r2/manuscript/supplement_revised_clean.pdf](revision_r2/manuscript/supplement_revised_clean.pdf)
- **R2 Editable Main Tables 1–4 (DOCX):** [revision_r2/manuscript/Tables_1_to_4_editable.docx](revision_r2/manuscript/Tables_1_to_4_editable.docx)
- **R2 Cover Letter (PDF):** [revision_r2/manuscript/cover_letter_revision.pdf](revision_r2/manuscript/cover_letter_revision.pdf)
- **R2 Frozen Master Summary (JSON):** [revision_r2/results/r2_master_summary.json](revision_r2/results/r2_master_summary.json)
- **Initial-submission Zenodo Archive (`v7`):** [doi:10.5281/zenodo.23610740](https://doi.org/10.5281/zenodo.23610740)

### Reproduce Complete Verification Offline (`v7` + `v8` R1 + `v9` R2)

```bash
python3 verify_r2.py
```

### Reproduce R2 Computational & Wet-Lab Audits from Frozen Data

```bash
python3 scripts/exp_r2_suite1_10seed.py
python3 scripts/exp_r2_suite2_10seed.py
python3 scripts/audit_r2_wetlab_full.py
python3 scripts/summarize_r2_all.py
python3 scripts/render_r2_figures.py
```

---

## Major Revision Release Notes (`v8-revision-2026-11-26`, preserved intact)

> **Major Revision Update (`v8-revision-2026-11-26`):** Adds the frozen 11-fold larger, strictly homology-isolated DBAASP benchmark (`revision_r1/data/dbaasp_expanded/`, 3,565 peptides: 3,120 train / 223 val / 222 untouched independent test; 0 cross-split pairs >=70% global NW identity), all multi-seed computational suites & ablations (`scripts/`, `revision_r1/results/`: KL-beta, 21x MSE scaling, padding masking, statistical baselines, capacity-matched LSTM/Transformer-LM, non-diffusion GRU-VAEs, frozen v7 256x5 replays, PCA metric-redundancy audit, 6-rule OD600 sensitivity and AMPGen 0/27 overlap audit), and compiled revised manuscripts/supplement/editable tables (`revision_r1/manuscript/`). All initial-submission `v7-2026-10-24` files and hashes remain intact; run `python3 verify_r1.py` to verify both `v7` (2,630 + 4,802 checks) and all `v8` revision digests offline.

- **R1 Revised Manuscript (Highlighted PDF):** [revision_r1/manuscript/main_highlighted.pdf](revision_r1/manuscript/main_highlighted.pdf)
- **R1 Revised Manuscript (Clean PDF):** [revision_r1/manuscript/main_clean.pdf](revision_r1/manuscript/main_clean.pdf)
- **R1 Revised Supplement (Highlighted PDF):** [revision_r1/manuscript/supplement_revised.pdf](revision_r1/manuscript/supplement_revised.pdf)
- **R1 Editable Main Tables 1–4 (DOCX):** [revision_r1/manuscript/Tables_1_to_4_editable.docx](revision_r1/manuscript/Tables_1_to_4_editable.docx)

---

## Initial Submission Release Notes (`v7-2026-10-24`, preserved verbatim below)

Release: **v7-2026-10-24**. Article: **Separating reconstruction, generation and antibacterial activity in antimicrobial peptide design**.

Public version: [v7-2026-10-24](https://github.com/wanghongsheng01/bib-amp-review-materials-20261023/tree/v7-2026-10-24). This version adds Zihan Zeng as the second author, with the affiliation Polytechnic Institute, Zhejiang University, Hangzhou, 310015, China, and the contribution “Z.H.Z. led wetlab experiments.” It also adds Xingxu Huang as the fifth author, affiliated with Laboratory of Pancreatic Disease, The First Affiliated Hospital, Zhejiang University School of Medicine, Hangzhou, 310058, China, and records the contribution “F.L. and X.X.H. conceived of the study and supervised its performance.” It retains the v6 author-guideline revisions and 48 verified academic references plus one formal data/software citation. Scientific data, model code and checkpoints are unchanged from v4. Earlier version tags remain available.

Authors: **Hongsheng Wang, Zihan Zeng, Fei Wu, Feng Lin and Xingxu Huang**.

The data, code and supplementary materials for this version are archived as **Data and code for Separating reconstruction, generation and antibacterial activity in antimicrobial peptide design** at Zenodo: [doi:10.5281/zenodo.23610740](https://doi.org/10.5281/zenodo.23610740). The archive contains the frozen reproducibility materials; manuscript and cover-letter files are provided in this repository.

[Article PDF](manuscript/main.pdf) · [Supplement PDF](supplement/supplement.pdf) · [Editable Table 1](manuscript/Table_1_editable.docx) · [Complete supplementary CSV tables](supplement/tables/)

This repository accompanies the AMP manuscript and supplement. It contains the computational evidence, laboratory measurements, train/development inputs, implemented model code and fixed model weights used to examine sequence representation, reconstruction, generation and activity-related analyses.

## Reproduce the reported calculations

From the repository root, using Python 3:

```bash
python3 verify_all.py
```

The command checks file integrity, reruns the offline computational verification, recalculates the laboratory endpoint summaries and verifies all supplementary tables. The computational verifier passes **2,630 checks**, including sequence-derived reconstruction counts, all **96 distribution distances**, activity-error aggregates and matched-training records. The laboratory verifier checks **3,240 OD600 measurements**, **324 replicate series**, **108 peptide–strain endpoints** and the complete concentration-threshold table. The supplementary verifier passes **4,802 checks** across all 30 complete CSV tables and six architecture-source bindings. No network connection or third-party Python package is needed for these calculations. Computational audit helpers run in a temporary workspace, preserving the released results and their hashes. The root command writes only the ignored `verification_run.json` run receipt.

## Contents

| Directory | Contents |
|---|---|
| `revision_r2/` | Second Revision (`v9`) 10-seed results, FLOPs ledger, wet-lab 6-rule audit, vector figures, compiled PDFs, `.tex` sources and editable Tables 1–4 |
| `revision_r1/` | First Revision (`v8`) frozen 3,565-peptide homology-isolated DBAASP benchmark, R1 results and R1 manuscripts |
| `scripts/` | All R1 and R2 experiment, audit, FLOPs-profiling, figure-rendering and manuscript-building scripts |
| `compute/` | Saved computational observations, independent calculation code, source bindings and derived tables |
| `wetlab/` | Peptide source records, characterization data, OD600 observations, original MIC values and separately labelled algorithmic endpoints |
| `data/train_dev/` | Four original CSV inputs: 279 training and 41 development peptides, with descriptor and cohort representations |
| `model/` | H5 implementations, corrected source dependencies, frozen numerical configurations, scalers and source-change provenance |
| `weights/` | Three final VAE states, three final DDPM EMA states and the terminal LSTM final checkpoint |
| `environment/` | Original package inventory and recorded runtime versions |
| `manuscript/`, `supplement/` | Initial-submission article, cover letter, editable table, four figures and plotting scripts; supplement and 30 complete CSV tables |

`MANIFEST.json` binds packaged files to SHA256 hashes. The computational input manifest additionally records the source repository commit, original Git blob/hash, packaged hash and any field-selection transformation. `weights/MANIFEST.json` identifies all seven checkpoint files by model arm and role.

## Scientific scope

The four-arm computational analysis uses one fitted configuration/seed and training/development data. The paired 21-class CE/MSE comparison and the scalar and terminal-LSTM comparators have the different scopes described in the manuscript. Development reuse and a single fitted run do not establish independent-replicate inference. Activity regressions concern recorded activity observations. The experimental panel characterizes all 27 tested peptides across four strains, separately from the model comparison.

Reported MIC values and retrospective OD600-based endpoint calls remain separate datasets. The original `N` code is preserved and is not imputed as zero, a numeric MIC or a verified negative. Certificate data and solubility observations retain their supplier-reported status.

The verified commands reproduce calculations from saved outputs. They do not retrain the models or regenerate samples from the checkpoints. Code, inputs, configurations and checkpoints are supplied for further computational reproduction; [model/README.md](model/README.md) provides the training commands and recorded execution settings. Training and checkpoint loading were not rerun for this release.

## Provenance and use

The early implementation is pinned to [3DHumanRehab/AMP, e7486fb](https://github.com/3DHumanRehab/AMP/tree/e7486fb714cbf5c663cc01052e42fb63d4ba3a40). The subsequent computational source is pinned to [the author-provided H5 snapshot, f1b748d](https://github.com/wanghongsheng01/amp-claude-handoff-20261013/tree/f1b748d21386e1d1683a0b6e92cbcf9a208a4d2b). See [COPYRIGHT_AND_USE.md](COPYRIGHT_AND_USE.md) for retained source rights and applicable conditions of use.

## Editable documents and figures

The article uses the included OUP LaTeX class. Compile `revision_r2/manuscript/main_highlighted.tex`, `main_clean.tex`, `supplement_revised.tex`, and `cover_letter_revision.tex` with pdfLaTeX three times for cross-references. Figure data inputs, dependencies and deterministic plotting commands are provided in `scripts/render_r2_figures.py`. All figures have editable vector PDF/SVG sources and embedded accessibility Alt text.
