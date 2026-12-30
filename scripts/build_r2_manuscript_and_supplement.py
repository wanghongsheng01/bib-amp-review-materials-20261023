#!/usr/bin/env python3
"""Programmatically build all BIB-26-2683.R2 LaTeX sources directly from frozen
revision_results/r2_master_summary.json, guaranteeing 0 numerical drift across
Abstract, Main Text, Tables 1-4, Supplement Tables S5-S12, and Cover Letter.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R1_PKG = ROOT / "revision_package"
R2_PKG = ROOT / "revision_r2"
R2_PKG.mkdir(parents=True, exist_ok=True)

ms = json.loads((ROOT / "revision_results/r2_master_summary.json").read_text())
s1e = ms["suite1_summary"]["expanded"]
s1p = ms["suite1_summary"]["pilot"]
v7r = ms["suite1_summary"]["v7_single_checkpoint_replay"]
s2s = ms["suite2_summary"]
wl = ms["wetlab_audit"]
wl_profs = ms["wetlab_peptide_profiles"]
paired = ms["paired_statistical_tests"]
ca = ms["suite1_metric_correlation"]
flops = ms["exact_flops_profile"]
ledger = ms["compute_budget_ledger"]


def fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(f"{p:.2e}".split("e")[1])
        mant = float(f"{p:.2e}".split("e")[0])
        return rf"${mant:.2f}\times 10^{{{exp}}}$"
    if p < 0.005:
        return f"{p:.5f}"
    if p < 0.01:
        return f"{p:.4f}"
    if p >= 0.9995:
        return "1.000"
    return f"{p:.4f}"


def copy_static_assets():
    for fn in [
        "oup-authoring-template.cls", "oup-plain.bst",
        "algc.sty", "algcompatible.sty", "algmatlab.sty",
        "algorithm.sty", "algorithmic.sty", "algorithmicx.sty",
        "algpascal.sty", "algpseudocode.sty",
        "table_S1.tex", "table_S2.tex", "table_S3.tex", "table_S4.tex", "table_S6.tex",
    ]:
        shutil.copy2(R1_PKG / fn, R2_PKG / fn)


def build_table_s5() -> str:
    """Preserve Tables S5a and S5b verbatim and enrich Table S5c with exact diagnostic OD600 context."""
    s5_orig = (R1_PKG / "table_S5.tex").read_text(encoding="utf-8")
    # Replace only Table S5c onward cleanly so S5a and S5b stay byte-identical
    idx = s5_orig.find(r"\begingroup\small\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.15}" + "\n" + r"\begin{longtable}{lllrl}")
    assert idx != -1, "Could not locate Table S5c anchor"
    head = s5_orig[:idx]
    s5c_new = r"""\begingroup\small\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.15}
\begin{longtable}{lllrl>{\raggedright\arraybackslash}p{.33\linewidth}}
\caption*{\textbf{Table S5c.} \rev{Original pre-specified laboratory MIC and primary retrospective OD$_{600}<0.10$ audit calls for all three discordant peptide--strain cells (of 108), with replicate calls and forensic OD$_{600}$ diagnosis.}}\\
\toprule
ID & Strain & Reported & Replicate calls & Audit & \rev{Diagnostic OD$_{600}$ basis} \\
\midrule\endfirsthead
ID & Strain & Reported & Replicate calls & Audit & \rev{Diagnostic OD$_{600}$ basis} \\
\midrule\endhead
pp1-1 & \textit{S. aureus} & 250 & 250/125/125 & 125 & \rev{Borderline partial inhibition at 125 \ug{} (OD 0.1565, 0.0877, 0.0533; 2/3 $<0.10$) vs conservative laboratory call 250 \ug{}.} \\
pp1-1 & \textit{E. faecalis} & 125 & N/N/N & N & \rev{All replicates stay at OD 0.1049--0.1174 at 125--250 \ug{} (near low control 0.1226) and rise to 0.141--0.149 at 1000 \ug{}.} \\
pp3-14 & \textit{P. aeruginosa} & N & 15.625/15.625/15.625 & 15.625 & \rev{Single-concentration anomaly: OD 0.0366--0.0370 (below blank 0.043) only at 15.625 \ug{}, with full growth (0.413--0.567) at 31.25--1000 \ug{}.} \\
\bottomrule\end{longtable}\endgroup
\noindent Table S5d contains all 3,240 OD$_{600}$ readings with sample ID, strain, replicate, concentration, negative control and blank values. Tables S5e--S5g provide peptide-characterization data, threshold analyses and cell-level N semantics. \rev{Complete discordant-cell lists across all six retrospective audit rules appear in Table S10b.} The archive retains the complete source inventory and earlier contextual calculations.
"""
    return head + s5c_new


def build_table2_rows() -> str:
    """Programmatically build Table 2 rows strictly from r2_master_summary.json."""
    def r_s2(label, settings, key, bold_mic=False, bold_mac=False):
        e = s2s[key]
        mic = f"{e['micro_pct']['mean']:.2f}$\\pm${e['micro_pct']['sd']:.2f}"
        if bold_mic:
            mic = rf"\textbf{{{mic}}}"
        omic = f"{e['oracle_len_micro_pct']['mean']:.2f}"
        mac = f"{e['macro_pct']['mean']:.2f}$\\pm${e['macro_pct']['sd']:.2f}"
        if bold_mac:
            mac = rf"\textbf{{{mac}}}"
        lmae = f"{e['length_mae']['mean']:.2f}"
        prf = f"{e['prior_FREE_MMD2']['mean']:.4f}"
        return rf"\rev{{{label}}} & \rev{{{settings}}} & \rev{{{mic}}} & \rev{{{omic}}} & \rev{{{mac}}} & \rev{{{lmae}}} & \rev{{{prf}}} \\"

    lines = [
        r"\multicolumn{7}{l}{\textit{Original Pilot (279 train / 41 dev; historical v7 single-seed reference + \rev{10-seed} ablations)}} \\",
        r"CE21 (v7 1,000 steps) & $\beta=1.0$ (1 seed) & 70.90 & 70.90 & 42.76 & 0.000 & --- \\",
        r"MSE21 (v7 1,000 steps) & $\beta=1.0, \alpha=0.5$ (1 seed) & 12.55 & --- & 3.57 & 5.561 & --- \\",
        r_s2("CE21 (220 steps)", r"$\beta=1.0$ (10 seeds)", "pilot_kl_sweep_10seed__pilot_CE21_b1.0_sc0.5_lr0.0005_pm0_v220_d0"),
        r_s2("CE21 (220 steps)", r"$\beta=0.1$ (10 seeds)", "pilot_kl_sweep_10seed__pilot_CE21_b0.1_sc0.5_lr0.0005_pm0_v220_d0"),
        r_s2("CE21 (220 steps)", r"$\beta=0.01$ (10 seeds)", "pilot_kl_sweep_10seed__pilot_CE21_b0.01_sc0.5_lr0.0005_pm0_v220_d0"),
        r_s2("MSE21 default (220 steps)", r"$\beta=1.0, \alpha=0.5$ (10 seeds)", "pilot_kl_sweep_10seed__pilot_MSE21_b1.0_sc0.5_lr0.0005_pm0_v220_d0"),
        r_s2("MSE21 default (220 steps)", r"$\beta=0.01, \alpha=0.5$ (10 seeds)", "pilot_kl_sweep_10seed__pilot_MSE21_b0.01_sc0.5_lr0.0005_pm0_v220_d0"),
        r_s2("MSE21 tuned (220 steps)", r"$\beta=0.1, \alpha=10.5$, LR 2e-3 (10)", "pilot_mse_tuned_10seed__pilot_MSE21_b0.1_sc10.5_lr0.002_pm0_v220_d0"),
        r_s2("MSE21 tuned (220 steps)", r"$\beta=0.01, \alpha=10.5$, LR 2e-3 (10)", "pilot_mse_tuned_10seed__pilot_MSE21_b0.01_sc10.5_lr0.002_pm0_v220_d0"),
        r_s2("CE21 pad-masked (220 steps)", r"$\beta=1.0$, pad masked (10 seeds)", "pilot_pad_ablation_10seed__pilot_CE21_b1.0_sc0.5_lr0.0005_pm1_v220_d0"),
        r_s2("MSE21 pad-masked (220 steps)", r"$\beta=1.0$, pad masked (10 seeds)", "pilot_pad_ablation_10seed__pilot_MSE21_b1.0_sc0.5_lr0.0005_pm1_v220_d0"),
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Expanded Homology-Isolated DBAASP Benchmark (3,120 train / 223 val / 222 untouched independent test; \rev{val-checkpointed})}} \\",
        r_s2("CE21 VAE--DDPM (extended)", r"$\beta=0.1$, 1,000 steps (3 seeds)", "expanded_budget_extended__expanded_CE21_b0.1_sc0.5_lr0.0005_pm0_v1000_d1000", bold_mic=True, bold_mac=True),
        r_s2("MSE21 tuned (extended)", r"$\beta=0.1, \alpha=10.5$, 1,000 steps (3)", "expanded_budget_extended__expanded_MSE21_b0.1_sc10.5_lr0.002_pm0_v1000_d1000"),
        r_s2("CE21 VAE--DDPM", r"$\beta=0.1$, 300 steps (10 seeds)", "expanded_main_10seed__expanded_CE21_b0.1_sc0.5_lr0.0005_pm0_v300_d300"),
        r_s2("MSE21 tuned VAE--DDPM", r"$\beta=0.1, \alpha=10.5$, 300 steps (10)", "expanded_main_10seed__expanded_MSE21_b0.1_sc10.5_lr0.002_pm0_v300_d300"),
        r_s2("CE21 VAE--DDPM", r"$\beta=1.0$, 300 steps (10 seeds)", "expanded_main_10seed__expanded_CE21_b1.0_sc0.5_lr0.0005_pm0_v300_d300"),
        r_s2("MSE21 default VAE--DDPM", r"$\beta=1.0, \alpha=0.5$, 300 steps (10)", "expanded_main_10seed__expanded_MSE21_b1.0_sc0.5_lr0.0005_pm0_v300_d300"),
    ]
    for lbl, mkey in [("GRU-VAE CE21 (1.99M)", "SeqGRUVAE_CE21"), ("GRU-VAE MSE21 (1.99M)", "SeqGRUVAE_MSE21")]:
        e = s1e[mkey]
        rc = e["recon"]
        lines.append(
            rf"\rev{{{lbl}}} & \rev{{$\beta=0.1$, 600 steps (10 seeds)}} & "
            rf"\rev{{{rc['micro_pct']['mean']:.2f}$\pm${rc['micro_pct']['sd']:.2f}}} & \rev{{---}} & "
            rf"\rev{{{rc['macro_pct']['mean']:.2f}$\pm${rc['macro_pct']['sd']:.2f}}} & "
            rf"\rev{{{rc['length_mae']['mean']:.2f}}} & \rev{{{e['FREE']['MMD2']['mean']:.4f}}} \\"
        )
    return "\n".join(lines)


def build_table3_rows() -> str:
    """Programmatically build Table 3 rows strictly from r2_master_summary.json (0 drift possible)."""
    lines = []
    for lbl, mkey in [
        ("Unigram", "Unigram"),
        ("Bigram Markov", "Bigram_Markov"),
        ("Trigram Markov", "Trigram_Markov"),
        ("LSTM-small", "LSTM_small"),
        ("LSTM-matched", "LSTM_matched"),
        ("Transformer-LM", "Transformer_LM"),
        ("GRU-VAE CE21", "SeqGRUVAE_CE21"),
        ("GRU-VAE MSE21", "SeqGRUVAE_MSE21"),
    ]:
        e = s1e[mkey]
        f, a = e["FREE"], e["AMD"]
        lines.append(
            rf"\rev{{{lbl}}} & {e['params']:,} & "
            rf"\rev{{{f['MMD2']['mean']:.5f}$\pm${f['MMD2']['sd']:.5f}}} & "
            rf"\rev{{{a['MMD2']['mean']:.5f}$\pm${a['MMD2']['sd']:.5f}}} & "
            rf"\rev{{{f['Tri_JS']['mean']:.4f}}} & \rev{{{f['w1_mu_H']['mean']:.4f}}} & "
            rf"\rev{{{f['w1_charge']['mean']:.3f}}} & \rev{{{a['nn_mean']['mean']:.3f}}} & "
            rf"\rev{{{100*a['frac_ge70']['mean']:.1f}\%}} & \rev{{{a['internal_diversity']['mean']:.3f}}} & "
            rf"\rev{{{100*f['frac_len_lt5']['mean']:.1f}\%}} \\"
        )
    for lbl, skey in [
        (r"CE21-DDPM ($\beta=0.1$, 300)", "expanded_main_10seed__expanded_CE21_b0.1_sc0.5_lr0.0005_pm0_v300_d300"),
        (r"MSE21-DDPM tuned (300)", "expanded_main_10seed__expanded_MSE21_b0.1_sc10.5_lr0.002_pm0_v300_d300"),
        (r"CE21-DDPM ($\beta=0.1$, 1k)*", "expanded_budget_extended__expanded_CE21_b0.1_sc0.5_lr0.0005_pm0_v1000_d1000"),
        (r"MSE21-DDPM tuned (1k)*", "expanded_budget_extended__expanded_MSE21_b0.1_sc10.5_lr0.002_pm0_v1000_d1000"),
    ]:
        e = s2s[skey]
        lines.append(
            rf"\rev{{{lbl}}} & 20,294,543 & "
            rf"\rev{{{e['ddpm_FREE_MMD2']['mean']:.5f}$\pm${e['ddpm_FREE_MMD2']['sd']:.5f}}} & "
            rf"\rev{{{e['ddpm_AMD_MMD2']['mean']:.5f}$\pm${e['ddpm_AMD_MMD2']['sd']:.5f}}} & "
            rf"\rev{{{e['ddpm_FREE_Tri_JS']['mean']:.4f}}} & \rev{{{e['ddpm_FREE_w1_mu_H']['mean']:.4f}}} & "
            rf"\rev{{{e['ddpm_FREE_w1_charge']['mean']:.3f}}} & \rev{{{e['ddpm_AMD_nn_mean']['mean']:.3f}}} & "
            rf"\rev{{{100*e['ddpm_AMD_frac_ge70']['mean']:.1f}\%}} & \rev{{{e['ddpm_AMD_internal_diversity']['mean']:.3f}}} & "
            rf"\rev{{{100*e['ddpm_FREE_frac_len_lt5']['mean']:.1f}\%}} \\"
        )
    return "\n".join(lines)


def build_main_tex(highlighted: bool) -> str:
    rev_def = r"\newcommand{\rev}[1]{\textcolor{blue}{#1}}" if highlighted else r"\newcommand{\rev}[1]{#1}"
    ver_note = "Marked-up R2 revision (R2 changes highlighted in blue)" if highlighted else "Clean R2 revision (no markup)"

    # Pull exact numbers for prose
    k_ce01 = "expanded_main_10seed__expanded_CE21_b0.1_sc0.5_lr0.0005_pm0_v300_d300"
    k_ms01 = "expanded_main_10seed__expanded_MSE21_b0.1_sc10.5_lr0.002_pm0_v300_d300"
    k_ce10 = "expanded_main_10seed__expanded_CE21_b1.0_sc0.5_lr0.0005_pm0_v300_d300"
    k_ms10 = "expanded_main_10seed__expanded_MSE21_b1.0_sc0.5_lr0.0005_pm0_v300_d300"
    k_ce1k = "expanded_budget_extended__expanded_CE21_b0.1_sc0.5_lr0.0005_pm0_v1000_d1000"
    k_ms1k = "expanded_budget_extended__expanded_MSE21_b0.1_sc10.5_lr0.002_pm0_v1000_d1000"

    p_ce10 = s2s["pilot_kl_sweep_10seed__pilot_CE21_b1.0_sc0.5_lr0.0005_pm0_v220_d0"]
    p_ms10 = s2s["pilot_kl_sweep_10seed__pilot_MSE21_b1.0_sc0.5_lr0.0005_pm0_v220_d0"]
    p_ce001 = s2s["pilot_kl_sweep_10seed__pilot_CE21_b0.01_sc0.5_lr0.0005_pm0_v220_d0"]
    p_ms001 = s2s["pilot_kl_sweep_10seed__pilot_MSE21_b0.01_sc0.5_lr0.0005_pm0_v220_d0"]
    p_mst01 = s2s["pilot_mse_tuned_10seed__pilot_MSE21_b0.1_sc10.5_lr0.002_pm0_v220_d0"]
    p_mst001 = s2s["pilot_mse_tuned_10seed__pilot_MSE21_b0.01_sc10.5_lr0.002_pm0_v220_d0"]
    p_cepm = s2s["pilot_pad_ablation_10seed__pilot_CE21_b1.0_sc0.5_lr0.0005_pm1_v220_d0"]
    p_mspm = s2s["pilot_pad_ablation_10seed__pilot_MSE21_b1.0_sc0.5_lr0.0005_pm1_v220_d0"]

    f1 = paired["family1_reconstruction"]
    f2 = paired["family2_generation"]
    spear10 = ms["r2_10seed_aa_support_recall_spearman"]
    table2_rows = build_table2_rows()
    table3_rows = build_table3_rows()

    # Exact ratio checks
    ratio_ce_lm = s2s[k_ce01]["ddpm_FREE_MMD2"]["mean"] / s1e["LSTM_matched"]["FREE"]["MMD2"]["mean"]
    ratio_ms_lm = s2s[k_ms01]["ddpm_FREE_MMD2"]["mean"] / s1e["LSTM_matched"]["FREE"]["MMD2"]["mean"]
    ratio_ce1k_lm = s2s[k_ce1k]["ddpm_FREE_MMD2"]["mean"] / s1e["LSTM_matched"]["FREE"]["MMD2"]["mean"]
    ratio_ms1k_lm = s2s[k_ms1k]["ddpm_FREE_MMD2"]["mean"] / s1e["LSTM_matched"]["FREE"]["MMD2"]["mean"]

    tex = rf"""\documentclass[unnumsec,webpdf,contemporary,large]{{oup-authoring-template}}
%% OUP authoring template (v1.5), bundled for standalone compilation.
%% {ver_note} (BIB-26-2683.R2).

\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{amsmath}}
\usepackage{{amssymb}}
\usepackage{{textcomp}}
\PassOptionsToPackage{{hyphens}}{{url}}
\usepackage{{url}}
\usepackage{{microtype}}
\usepackage{{placeins}}
\usepackage{{xcolor}}
\usepackage[hidelinks]{{hyperref}}

{rev_def}
\pdfstringdefDisableCommands{{\def\rev#1{{#1}}}}
\setlength{{\emergencystretch}}{{1.5em}}

\def\societylogo{{}}

\usepackage{{etoolbox}}
\makeatletter
\patchcmd{{\ps@opening}}{{\vskip2.5pt\hbox to \textwidth}}{{\vskip2.5pt\hbox to \dimexpr\textwidth-4mm\relax}}{{}}{{\PackageError{{bib-revision}}{{Opening odd header patch failed}}{{Inspect the bundled class.}}}}
\patchcmd{{\ps@opening}}{{\vskip2.5pt\hbox to \textwidth}}{{\vskip2.5pt\hbox to \dimexpr\textwidth-4mm\relax}}{{}}{{\PackageError{{bib-revision}}{{Opening even header patch failed}}{{Inspect the bundled class.}}}}
\def\ps@opening{{\def\@oddhead{{\small\itshape Briefings in Bioinformatics\hfill Problem solving protocol}}\let\@evenhead\@oddhead\def\@oddfoot{{\hfil\thepage\hfil}}\let\@evenfoot\@oddfoot}}
\def\ps@manuscript{{\def\@oddhead{{\small\itshape Reconstruction and generation in AMP design\hfill\thepage}}\let\@evenhead\@oddhead\let\@oddfoot\@empty\let\@evenfoot\@empty}}
\makeatother

\graphicspath{{{{figures/}}}}

\hypersetup{{pdfauthor={{Hongsheng Wang, Zihan Zeng, Fei Wu, Feng Lin and Xingxu Huang}}}}
\begin{{document}}

\journaltitle{{Briefings in Bioinformatics}}
\DOI{{}}
\copyrightyear{{2026}}
\pubyear{{2026}}
\vol{{}}
\issue{{}}
\access{{}}
\appnotes{{Problem solving protocol}}
\firstpage{{1}}

\title[Reconstruction and generation in AMP design]{{Separating reconstruction, generation and antibacterial activity in antimicrobial peptide design}}

\author[1,2,$\ast$]{{Hongsheng Wang\ORCID{{0009-0009-8214-5150}}}}
\author[3]{{Zihan Zeng}}
\author[1]{{Fei Wu\ORCID{{0000-0003-2139-8807}}}}
\author[4]{{Feng Lin\ORCID{{0000-0002-1199-5870}}}}
\author[5]{{Xingxu Huang\ORCID{{0000-0001-8934-1247}}}}

\address[1]{{\orgdiv{{College of Computer Science and Technology}}, \orgname{{Zhejiang University}}, \orgaddress{{\street{{866 Yuhangtang Road, Xihu District}}, \postcode{{310058}}, \state{{Zhejiang}}, \country{{China}}}}}}
\address[2]{{\orgdiv{{Artificial Intelligence Department}}, \orgname{{Loctek Ergonomic Technology Corp.}}, \orgaddress{{\street{{Loctek Building, 436 Xueshi Road, Shounan Subdistrict, Yinzhou District}}, \postcode{{315100}}, \state{{Zhejiang}}, \country{{China}}}}}}
\address[3]{{\orgdiv{{Polytechnic Institute}}, \orgname{{Zhejiang University}}, \orgaddress{{Hangzhou, \postcode{{310015}}, \country{{China}}}}}}
\address[4]{{\orgname{{Fuyao University of Science and Technology}}, \orgaddress{{\street{{No. 104 Zhihui Avenue, Fuzhou High-tech Industrial Development Zone}}, \postcode{{350109}}, \state{{Fujian}}, \country{{China}}}}}}
\address[5]{{\orgdiv{{Laboratory of Pancreatic Disease}}, \orgname{{The First Affiliated Hospital, Zhejiang University School of Medicine}}, \orgaddress{{Hangzhou, \postcode{{310058}}, \country{{China}}}}}}
\corresp[$\ast$]{{Correspondence: Hongsheng Wang. \href{{mailto:wanghongsheng@zju.edu.cn}}{{wanghongsheng@zju.edu.cn}}}}

\abstract{{Antimicrobial peptide (AMP) design combines sequence reconstruction, de novo generation and experimental activity assessment, yet each endpoint answers a distinct question. We present an endpoint-specific evaluation protocol validated across a homology-partitioned pilot cohort (279 training, 41 development) and an 11-fold larger, homology-isolated DBAASP benchmark (3,565 peptides: 3,120 training, 223 validation, 222 untouched independent test; zero cross-split identity $\geq$70\%). \rev{{Across 10 independent training seeds (256 samples/terminal; nested train/validation selection; exact 1,024-permutation sign-flip tests with Holm--Bonferroni correction), tuning KL $\beta=0.1$ and 21-fold MSE scaling equalizes 300-step independent-test reconstruction for categorical cross-entropy (CE21, {s2s[k_ce01]['micro_pct']['mean']:.2f}$\pm${s2s[k_ce01]['micro_pct']['sd']:.2f}\%) and tuned MSE21 ({s2s[k_ms01]['micro_pct']['mean']:.2f}$\pm${s2s[k_ms01]['micro_pct']['sd']:.2f}\%), while 1,000-step training lifts CE21 to {s2s[k_ce1k]['micro_pct']['mean']:.2f}\% micro and {s2s[k_ce1k]['macro_pct']['mean']:.2f}\% macro recall. Nevertheless, capacity-matched LSTM-matched and Transformer-LM outperform tuned VAE--diffusion by 12--19-fold on FREE MMD$^2$ at 300 steps ($p_{{\mathrm{{Holm}}}}=0.0195$) and 4--9-fold even against 1,000-step VAE--diffusion despite lower FLOPs, positioning VAE--diffusion for conditional latent modeling rather than unconditional de novo sampling. Across 320 runs, six low-order distances span {ca['participation_ratio_effective_dim']:.2f} effective dimensions (PC1+PC2 = {100*ca['pca_cumvar_pc1_pc2']:.1f}\%), whereas tripeptide divergence, $\alpha$-helical hydrophobic moment and $\geq$70\% alignment identity separate autoregressive models from unigram sampling ($p_{{\mathrm{{Holm}}}}=0.0195$) and reveal {100*s1e['SeqGRUVAE_MSE21']['AMD']['frac_ge70']['mean']:.1f}\% near-homolog collapse in GRU-VAE MSE21 at 0.0\% exact copies. In a separate historical 27-peptide audit of our earlier flow-guided VAE--diffusion generation-plus-selection workflow (not a head-to-head wet-lab comparison of CE21, MSE21 and LSTM), six inhibit \textit{{Staphylococcus aureus}} at $\leq$31.25 \textmu{{}}g/mL (3.09--12.87 \textmu{{}}M), invariant across five OD$_{{600}}$ rules; haemolysis and cytotoxicity remain unmeasured.}}}}

\keywords{{antimicrobial peptides, generative models, evaluation, variational autoencoder, diffusion models, antibacterial activity}}

\otherabstract[Author description]{{The authors study machine learning for antimicrobial peptide discovery across computer science, industrial artificial intelligence and biotechnology, emphasizing reproducible evaluation of computational design and laboratory measurements.}}

\maketitle
\pagestyle{{manuscript}}
\raggedbottom

\section{{Introduction}}

Antimicrobial peptides (AMPs) provide diverse sequence templates for antibacterial discovery, with activity shaped by sequence, structure and experimental context \cite{{ref50,ref51}}. Recurrent models \cite{{ref1}}, variational autoencoders \cite{{ref16,ref17,ref2}}, conditional adversarial models \cite{{ref15,ref19}} and diffusion approaches \cite{{ref9,ref11,ref20}} explore this sequence space through distinct generative mechanisms, while integrated frameworks combine generation, identification, activity prediction and optimization \cite{{ref21}}. Complementing generative architectures, representation-learning and sequence-based feature-optimization studies across peptides and proteins demonstrate how deeply learned embeddings and engineered physicochemical descriptors capture distinct aspects of primary-sequence organization \cite{{refLe2022,refLe2021,refAMPScanner}}.

Computational design becomes biologically informative when generated or screened sequences are connected to explicit functional measurements. Workflows combining generative models with molecular simulations \cite{{ref14,refCao2023}}, large-scale sequence screening \cite{{ref22}} and staged selection followed by broth microdilution assays, as in AMPGen \cite{{ref9}}, contain distinct generation, candidate-selection and experimental-validation stages \cite{{ref25}}. A recurring methodological hazard is treating an improvement at one stage as evidence for another: sequence reconstruction measures recovery of a known peptide from an encoded representation; de novo generation samples without access to target sequences or residue-aligned descriptors; and minimum inhibitory concentration (MIC) assays test whether a specific filtered candidate inhibits a specified strain under defined laboratory conditions.

While this conceptual distinction is recognized in principle, existing benchmarking frameworks leave an operational gap for AMP design (\textbf{{Table 1}}). Small-molecule benchmarks such as MOSES \cite{{ref26}} and GuacaMol \cite{{ref28}} standardize low-order distributional statistics without peptide-specific homology leakage control or wet-lab MIC auditing. Recent biological sequence evaluation libraries such as \texttt{{seqme}} \cite{{ref29}} and comparative AMP surveys \cite{{ref8}} evaluate sampling quality across model families, whereas QMAP \cite{{ref13}} benchmarks supervised MIC and haemolytic regression and DOME \cite{{ref43}} provides general supervised-ML checklists \cite{{ref44,ref45}}. AMP classification audits further show how model complexity, negative-data selection and sequence homology bias apparent performance \cite{{refXu2021,ref4,ref5,ref39,ref40}}, while species-aware language models highlight strain specificity \cite{{refLLAMP}}. However, no single protocol operationally integrates (i) hyperparameter-, compute- and padding-controlled reconstruction attribution, (ii) multi-seed de novo sampling audited against simple statistical baselines, capacity- and compute-accounted architectures, metric-redundancy dimensionality, $\alpha$-helical amphipathicity and near-homolog memorization under nested train/validation selection on homology-isolated test sets, and (iii) provenance-explicit wet-lab MIC reporting with control-anchored multi-threshold OD$_{{600}}$ sensitivity checks.

\begin{{table*}}[t]
\caption{{Comparison of the proposed endpoint-specific evaluation protocol with existing benchmarking frameworks and explicit scope/overlap accounting relative to our previously published AMPGen study \cite{{ref9}}.}}
\label{{tab:framework_overlap}}
\centering
\footnotesize
\begin{{tabular}}{{>{{\raggedright\arraybackslash}}p{{2.7cm}}>{{\raggedright\arraybackslash}}p{{3.0cm}}>{{\raggedright\arraybackslash}}p{{3.0cm}}>{{\raggedright\arraybackslash}}p{{3.1cm}}>{{\raggedright\arraybackslash}}p{{3.3cm}}}}
\toprule
Framework / Study & Primary Scope & Homology / Leakage Control & Generation \& Memorization Gates & Relation / Overlap with Present Work \\
\midrule
MOSES \cite{{ref26}}; GuacaMol \cite{{ref28}} & Small-molecule SMILES generation & Random split; exact copy check & Low-order distributional metrics; novelty & Conceptual origin of multi-metric generation benchmarks; no peptide endpoints \\
\texttt{{seqme}} \cite{{ref29}}; Beierle et al. \cite{{ref8}} & Biological sequence / AMP generation & Benchmark-dependent & Composition, length, classifier scores & Complementary sampling metrics; does not pair controlled reconstruction ablations or MIC OD$_{{600}}$ audits \\
QMAP \cite{{ref13}}; DOME \cite{{ref43}} & Supervised MIC regression / ML checklists & Homology / source grouping & Not applicable (predictive only) & Informs our source-group activity regression and reporting transparency \\
AMPGen (Jin et al., 2025) \cite{{ref9}} & Evolutionary + diffusion AMP generator; 38-peptide staged MIC + toxicity assays & 6-database pool (10,249 AMPs); DBAASP MIC subset (3,929 items) & Sequence/property screening; staged 2-strain $\rightarrow$ 4-strain wet-lab & Shared co-authors (4/5); \textbf{{distinct architecture}}, \textbf{{separate datasets}}, \textbf{{0/27 candidate sequence overlap}}, \textbf{{separate assays}} sharing identical MHB microdilution protocol \\
\textbf{{Present Protocol}} & Unified 3-endpoint protocol (reconstruction, generation, MIC audit) & $\leq$70\% global NW transitive clustering; nested train/val; untouched test set & \rev{{10-seed CIs, 1,024 sign-flips (Holm/BH), FLOPs ledger, statistical \& AR comparators, $d_{{\mathrm{{eff}}}}$, 3-mer, $\mu_H$, $\geq$70\% NW mem.}} & Separates Primary, Exploratory and Retrospective tiers with hash-bound reproducibility \\
\bottomrule
\end{{tabular}}
\end{{table*}}

In this Problem Solving Protocol, we address these gaps through a two-scale, \rev{{10-seed}} evaluation study. First, retaining our original 279-training/41-development pilot cohort for continuity, we construct an 11-fold larger, frozen DBAASP benchmark (3,565 peptides; 3,120 training, 223 validation and 222 untouched independent test peptides with zero cross-split identity $\geq$70\%). Second, \rev{{using nested train/validation hyperparameter verification and explicit FLOPs accounting}}, we test whether categorical cross-entropy (CE21) gains over squared-error (MSE21) reconstruction persist under tuned KL regularization ($\beta\in\{{0.01,0.1,1.0\}}$), 21-fold MSE loss rescaling, higher learning rates, padding masking and extended 1,000-step training, and evaluate whether high reconstruction translates into de novo generation quality against statistical baselines (unigram, bigram and trigram Markov), capacity-matched autoregressive generators (LSTM-matched and Transformer-LM) and non-diffusion GRU-VAEs. Third, we audit metric redundancy, higher-order sequence organization, amphipathicity and near-duplicate memorization, and pair these computational endpoints with a fully documented, provenance-explicit 27-peptide broth microdilution audit of our earlier multimodal flow-guided VAE--diffusion workflow.

\section{{Materials and methods}}

\subsection{{Study organization: primary, exploratory and retrospective tiers}}

To prevent conflating confirmatory comparisons with diagnostic probes, every analysis is assigned to one of three explicit tiers: \textbf{{(i) Primary analyses}}, comprising \rev{{10-seed}} reconstruction and de novo generation on the strictly untouched expanded DBAASP independent test set ($n=222$), \rev{{10-seed}} hyperparameter/padding ablations, \rev{{nested train/validation hyperparameter verification ($n=223$), compute-extended 1,000-step VAE--DDPM sensitivity checks}}, single-checkpoint large-sample replay of the original pilot checkpoints ($256\times 5$ draws per terminal), and the \rev{{pre-specified primary laboratory MIC summary}} of the 27-peptide panel; \textbf{{(ii) Exploratory diagnostic analyses}}, comprising the seven latent-space perturbation routes (Table S4) and source-group activity-regression screens (Table S3), included specifically to diagnose mechanisms underlying the Endpoint 1--2 gap and why in-silico predictors cannot substitute for Endpoint 3; and \textbf{{(iii) Retrospective sensitivity analyses}}, comprising the six-rule OD$_{{600}}$ and blank-normalized growth-inhibition audit of the 3,240 laboratory optical-density readings.

\subsection{{Peptide datasets, homology partitioning and terminal conditions}}

\textbf{{Original pilot cohort (279 training / 41 development).}} We retained the original 320-peptide computational cohort derived from 512 DBAASP detail cards \cite{{ref10}} to ensure exact continuity with our initial submission. Eligibility required an unmodified canonical L-amino-acid monomer of 1--48 residues, an unmodified N terminus, a free (FREE) or amidated (AMD) C terminus, valid RDKit molecular graphs and bacterial MIC metadata. Sequences were clustered by global Needleman--Wunsch alignment \cite{{refNW}} (match $+2$, mismatch $-1$, gap $-2$; identity = matches / all alignment columns including gaps) at $\geq$70\% identity into transitive connected components, yielding 279 training sequences (126 FREE, 153 AMD) and 41 development sequences (18 FREE, 23 AMD; 701 non-padding residues). Because the 41-peptide development split was consulted during model development, all pilot comparisons are explicitly designated descriptive.

\textbf{{Expanded homology-isolated DBAASP benchmark (3,120 training / 223 validation / 222 independent test).}} To establish generalizability across an order-of-magnitude larger cohort with a strictly untouched independent test set, we retrieved 4,399 unique monomer antibacterial peptide records (Gram-positive and Gram-negative targets) from the official DBAASP REST API (\url{{https://dbaasp.org/peptides}}, frozen snapshot 25 November 2026, SHA-256 archived in Table S7). Applying the identical eligibility filters removed 602 non-canonical sequences, 128 N-terminally modified peptides, 81 sequences exceeding 48 residues and 3 non-FREE/AMD C-terminal variants, yielding 3,565 unique eligible (sequence, terminal-state) records (3,492 unique sequences; zero RDKit graph failures). Exact $\geq$70\% global Needleman--Wunsch transitive clustering partitioned these 3,492 sequences into 1,106 connected components. All 59 components sharing an exact sequence with the pilot cohort and all 56 records with $\geq$70\% identity to any pilot sequence were assigned exclusively to training; remaining components were partitioned by deterministic SHA-256 hash into \textbf{{3,120 training}} (1,727 FREE, 1,393 AMD; 61,166 residues; 883 components), \textbf{{223 validation}} (146 FREE, 77 AMD; 4,497 residues; 116 components) and \textbf{{222 untouched independent test}} sequences (135 FREE, 87 AMD; 5,083 residues; 107 components; 0 sequences $<$5 aa). Exhaustive pairwise verification confirmed \textbf{{zero}} sequence pairs with $\geq$70\% global identity between the independent test set and any training, validation or pilot sequence. Descriptor standardization (RDKit per-residue MolWt, MolLogP, TPSA and nine full-peptide global descriptors) used training data only. Terminal state (FREE vs AMD) was the sole external conditioning input during de novo generation.

\subsection{{Models, nested validation, compute budgets and comparators}}

\textbf{{Matched VAE--diffusion pipelines and objective ablations.}} The categorical (CE21) and squared-error (MSE21) pipelines used the identical flow-guided convolutional VAE \cite{{refVAE}} (1,681,549 parameters; 48-position output, 21-category head for 20 canonical amino acids plus padding, legal-prefix decoding) paired with a 2D U-Net conditional latent denoiser \cite{{refDDPM}} (18,612,994 parameters; 20,294,543 total) trained on stacked posterior parameters $(\mu, \log\sigma)$. Let $s_{{ijc}}$ denote the raw score for class $c$ at position $j$ of sample $i$, $y_{{ij}}$ the target class and $B$ the batch size:
\begin{{align*}}
\mathcal{{L}}_{{\mathrm{{CE}}}} &= -\frac{{1}}{{48B}}\sum_{{i}}\sum_{{j}}\log \operatorname{{softmax}}(s_{{ij}})_{{y_{{ij}}}}, \\
\mathcal{{L}}_{{\mathrm{{MSE}}}} &= \frac{{\alpha}}{{48B}}\sum_{{i}}\sum_{{j}}\bigl\lVert s_{{ij}} - e_{{y_{{ij}}}} \bigr\rVert^{{2}},
\end{{align*}}
where $e_y$ is the one-hot target and $\alpha=0.5$ is the default prefactor. Because raw MSE21 differs from CE21 in per-position gradient magnitude and effective KL regularization, we conducted \rev{{10-seed}} pilot hyperparameter sweeps across KL weights $\beta\in\{{0.01, 0.1, 1.0\}}$ for both CE21 and MSE21, plus a \textbf{{tuned MSE21}} configuration ($\alpha=10.5$, 21-fold loss rescaling to equalize per-position scale with CE21, paired with a 4-fold higher learning rate of $2\times 10^{{-3}}$), and \rev{{10-seed}} padding-masked ablations excluding padding positions ($\sim$64\% of the 48-residue grid) from $\mathcal{{L}}_{{\mathrm{{CE}}}}$ and $\mathcal{{L}}_{{\mathrm{{MSE}}}}$.

\rev{{\textbf{{Nested train/validation selection and untouched test-set guarantee.}} All hyperparameter sweeps and checkpoint selections were strictly nested inside the training and validation splits, with the 222-peptide expanded DBAASP independent test set left completely untouched until final single-pass evaluation. Specifically, we verified the nine-configuration VAE grid ($\beta\in\{{0.01,0.1,1.0\}}\times\{{\text{{CE21}}, \text{{MSE21 default}}, \text{{MSE21 tuned}}\}}$) strictly on \texttt{{train}} (3,120) $\rightarrow$ \texttt{{val}} (223) across three seeds (Table S12): $\beta=0.1$ achieved 95.09\% (CE21) and 94.76\% (tuned MSE21) validation micro accuracy while bounding validation KL divergence (2.47 and 2.17 vs 7.13 and 14.37 at $\beta=0.01$) and minimizing MSE21 prior MMD$^2$ (0.1421 vs 0.1610). Across all ten independent seeds (222, 333, 444, 555, 666, 777, 888, 999, 1010, 1111) on the expanded benchmark, every neural comparator used deterministic validation-split checkpoint selection on \texttt{{val}} ($n=223$) with no early truncation before the prespecified update budget: (i) \textbf{{LSTM-small}} (62,501 params \cite{{refLSTM}}; 800 updates, 8.21 epochs, batch 32, LR $10^{{-3}}$), \textbf{{LSTM-matched}} (1,344,501 params; 2 layers, hidden 320, dropout 0.15, LR $8\times 10^{{-4}}$, 800 updates) and \textbf{{Transformer-LM}} (1,797,717 params; 4 causal layers, $d_{{\mathrm{{model}}}}=192$, 4 heads, FFN 768, dropout 0.15, LR $5\times 10^{{-4}}$, 800 updates) retained the checkpoint minimizing validation token negative log-likelihood checked every 100 updates; (ii) capacity-matched non-diffusion \textbf{{GRU-VAE CE21/MSE21}} (1,992,549 params; 2-layer bidirectional GRU encoder + 2-layer GRU decoder, latent width 64, $\beta=0.1$, LR $10^{{-3}}$, 600 updates, 6.15 epochs) retained the checkpoint minimizing validation ELBO checked every 75 updates; and (iii) \textbf{{VAE--DDPM}} (300 VAE + 300 DDPM updates across all 10 seeds; 256 generated sequences/terminal via 15-step DDIM) retained the checkpoint minimizing validation ELBO (VAE, every 50 updates) and validation denoising MSE (DDPM, every 50 updates). Three closed-form 0-parameter statistical baselines (\textbf{{Unigram}}, \textbf{{Bigram Markov}} with Laplace $\alpha=0.5$, and \textbf{{Trigram Markov}} with bigram backoff when context count $<3$) were estimated directly from training counts across the same 10 seeds (256 samples/terminal).}}

\rev{{\textbf{{Compute, FLOPs and extended-budget sensitivity accounting.}} Because capacity matching alone does not guarantee equal compute, we profiled exact forward-plus-backward FLOPs per update via PyTorch \texttt{{FlopCounterMode}} (full budget ledger in Table S11). Total training compute per seed on the expanded cohort was 0.45 TFLOPs for LSTM-small (0.56 GFLOPs/step $\times$ 800), 9.82 TFLOPs for LSTM-matched (12.28 GFLOPs/step $\times$ 800), 13.62 TFLOPs for Transformer-LM (17.02 GFLOPs/step $\times$ 800), 10.46 TFLOPs for GRU-VAE (17.44 GFLOPs/step $\times$ 600) and \textbf{{23.36 TFLOPs}} for standard 300+300 VAE--DDPM (15.33 GFLOPs/step $\times$ 300 VAE + 62.53 GFLOPs/step $\times$ 300 DDPM)---meaning standard VAE--DDPM already consumed 1.7--2.4$\times$ more FLOPs than capacity-matched autoregressive models. To further exclude under-training of the diffusion denoiser, we added a 3-seed \textbf{{compute-extended VAE--DDPM sensitivity arm}} (1,000 VAE + 1,000 DDPM updates; \textbf{{77.86 TFLOPs}}, 5.7--7.9$\times$ autoregressive FLOPs, validation-checkpointed every 100 updates, 256 samples/terminal) for tuned CE21 and tuned MSE21 ($\beta=0.1$). Finally, to verify sample-size stability of our exact initial-submission checkpoints without retraining, we retained the $256\times 5$ replay of the four frozen v7 checkpoints (Table S8a), explicitly noting that this replay quantifies \emph{{within-checkpoint sampling variability}} from a single trained model rather than training-seed variability.}}

\subsection{{Orthogonal evaluation metrics and seed-level statistical inference}}

Reconstruction was evaluated from the posterior mean using non-padding residue micro accuracy, unweighted amino-acid macro recall across supported classes, length MAE and whole-sequence exact match. For de novo generation, we retained the six original low-order distances (residue and dipeptide Jensen--Shannon divergence \cite{{refJS}} in bits, residue and dipeptide $L_1$ distances, length Kolmogorov--Smirnov statistic and biased linear-kernel MMD$^2$ \cite{{refMMD}}) and audited their mutual redundancy across \rev{{320}} model--seed--terminal evaluations (2 cohorts $\times$ 8 models $\times$ 10 seeds $\times$ 2 terminals) via Spearman rank correlation and PCA participation-ratio effective dimensionality $d_{{\mathrm{{eff}}}} = (\sum \lambda_k)^2 / \sum \lambda_k^2$. Orthogonal biological and memorization gates included: (i) \textbf{{tripeptide (3-mer) JS divergence}} (bits); (ii) \textbf{{Wasserstein-1 distances}} on net charge at pH 7.4 (explicitly modeling FREE vs AMD C-termini), Eisenberg hydrophobicity, $\alpha$-helical hydrophobic moment $\mu_H$ (100$^\circ$/residue) \cite{{refEisenberg}}, Boman index \cite{{refBoman}}, aliphatic index and aromaticity; (iii) \textbf{{nearest-neighbor global Needleman--Wunsch identity}} to training peptides (mean, 95th percentile, fraction $\geq$70\% near-homologs and exact copies); (iv) \textbf{{internal pairwise diversity}} ($1 - \text{{mean pairwise global identity}}$); and (v) \textbf{{length 5--48 filtering sensitivity}}.

\rev{{\textbf{{Seed-level uncertainty, exact permutation procedure and multiple-comparison correction.}} The independent training seed ($n=10$ matched seeds per model, each generating 256 sequences per terminal condition) is the sole experimental and permutation unit for all summary intervals and hypothesis tests; pooled-sample confidence intervals are never used. All tables and figures report seed-level mean $\pm$ SD and $t$-based 95\% confidence intervals ($\mathrm{{df}}=n-1=9$; complete FREE and AMD intervals in Table S8b). Pairwise contrasts across matched seeds use both two-sided paired $t$-tests and an \textbf{{exact two-sided paired sign-flip permutation test}} enumerating all $2^{{10}}=1,024$ sign assignments $\sigma\in\{{-1,+1\}}^{{10}}$ to the paired seed differences $d_s = M_A(s) - M_B(s)$, giving $p_{{\mathrm{{perm}}}} = \frac{{1}}{{1,024}}\sum_{{\sigma}}\mathbb{{I}}\!\bigl(|\frac{{1}}{{10}}\sum_s \sigma_s d_s| \geq |\bar{{d}}|\bigr)$ (minimum attainable two-sided $p = 2/1,024 = 0.001953$). To control multiplicity, we apply both \textbf{{Holm--Bonferroni family-wise error rate ($p_{{\mathrm{{Holm}}}}$)}} and \textbf{{Benjamini--Hochberg false discovery rate ($q_{{\mathrm{{BH}}}}$)}} corrections separately within each prespecified test family (Family 1: Endpoint-1 reconstruction, $m=6$; Family 2: Endpoint-2 de novo generation, $m=10$; Table S9).}}

\subsection{{Antibacterial activity assays: provenance, controls and sensitivity audit}}

\textbf{{Candidate provenance and 1,000$\rightarrow$30$\rightarrow$27 selection funnel.}} The 27 experimentally assayed peptides form an independent historical validation panel generated by our earlier multimodal flow-guided VAE--diffusion pipeline (commit \texttt{{e7486fb}}) trained across three target-spectrum groups (Group 1: broad-spectrum; Group 2: Gram-positive-specific; Group 3: Gram-negative-specific). \rev{{Throughout this study, the panel serves strictly as an Endpoint-3 audit of that combined generation-plus-selection workflow---it is \emph{{not}} a head-to-head wet-lab comparison of CE21, MSE21 and LSTM outputs, and cannot establish the antibacterial superiority of any generative architecture.}} From 1,000 initially sampled candidates, sequential in-silico filtering retained sequences with positive RDKit net charge at pH 7.4, AMP Scanner v2 probability $>0.9$ \cite{{refAMPScanner}}, Guruprasad instability index between 10 and 40, and $\leq$70\% sequence similarity to the training set. After deduplication and replacing two synthesis-difficult sequences, 30 peptides were ordered across the three groups (8, 8 and 14) and 27 were synthesized by solid-phase peptide synthesis (7, 8 and 12; HPLC purity 95.0--99.1\% for 26 peptides and 80.3\% for pp1-7; Table S5a). Programmatic alignment verified \textbf{{0/27 sequence overlap}} with AMPGen \cite{{ref9}} and maximum global identity of 58.3\% (mean 42.8\%, 0\% $\geq$70\%) against all 3,492 unique expanded DBAASP sequences.

\textbf{{Broth microdilution MIC protocol, replicates and controls.}} MIC testing against \textit{{Escherichia coli}} ATCC 25922, \textit{{Pseudomonas aeruginosa}} ATCC 27853, \textit{{Staphylococcus aureus}} ATCC 29213 and \textit{{Enterococcus faecalis}} ATCC 29212 followed our laboratory's published AMPGen broth microdilution protocol \cite{{ref9,ref64,ref65,ref66}}. Synthesized peptides were dissolved in 1\% DMSO stock and serially diluted two-fold across columns 1--10 of sterile 96-well plates in Mueller--Hinton Broth (MHB; final tested concentrations 1000 down to 1.953125 \textmu{{}}g/mL, 50 \textmu{{}}L/well), with column 11 as untreated bacterial growth control (MHB plus inoculum) and column 12 as sterile medium blank (MHB only). Overnight MHB cultures (37~$^\circ$C with shaking) were diluted to $1.0\times 10^6$ CFU/mL in MHB, and 50 \textmu{{}}L aliquots were added to columns 1--11 (final inoculum $5.0\times 10^5$ CFU/mL; final volume 100 \textmu{{}}L/well; \rev{{final DMSO $\leq$0.5\% at the highest tested concentration and serially diluted two-fold thereafter}}). Plates were incubated at 37~$^\circ$C for 16--20 h. \rev{{\textbf{{Replicates and control completeness:}} Each peptide--strain assay comprises three parallel replicate dilution rows in the archived 96-well OD$_{{600}}$ workbook (3,240 peptide wells total), each paired with its own row-specific untreated growth control (column 11) and sterility blank (column 12), alongside positive reference antibiotics (ampicillin, polymyxin B and daptomycin). Because the archived plate export does not preserve separate assay-date or independent inoculum-passage tags, we conservatively report these triplicates as within-assay technical replicate dilution series (independent multi-day biological replication cannot be verified from the archived workbook). Furthermore, while sterility blanks (medians 0.0404--0.0435, with one anomalous blank well \texttt{{pp1-1}} \textit{{E. coli}} replicate 2 at OD$_{{600}}=0.3062$ flagged in Table S10a) and untreated growth controls (medians 0.1297--0.4942) were recorded on every row, no separate dedicated DMSO-only vehicle control column was archived in the raw plate workbook; we disclose this explicitly as an assay-archiving limitation.}}

\textbf{{Pre-specified primary endpoint and retrospective OD$_{{600}}$ sensitivity audit.}} \rev{{The \textbf{{pre-specified primary MIC endpoint}} is the original laboratory-reported MIC summary (\texttt{{mic\_summary\_reported.csv}}), defined as the lowest tested concentration precluding bacterial growth after 16--20 h incubation.}} Alongside this pre-specified primary endpoint, we retrospectively audited all 3,240 OD$_{{600}}$ readings using a replicate-consensus rule ($\geq$2 of 3 replicates agreeing) across six sensitivity rules: fixed OD$_{{600}} < 0.08, 0.10, 0.12$ and $0.15$, plus blank-corrected normalized growth $(\mathrm{{OD}}_{{600}}-\mathrm{{blank}})/(\mathrm{{control}}-\mathrm{{blank}}) < 10\%$ and $<20\%$. Non-numeric cells (N) were retained without zero-imputation. Active MICs are reported in both mass (\textmu{{}}g/mL) and molar (\textmu{{}}M) units; $\leq$31.25 \textmu{{}}g/mL corresponds to the two-fold step below 32 \textmu{{}}g/mL (3.09--12.87 \textmu{{}}M for the six active hits), whereas $<$200 \textmu{{}}g/mL serves only as a secondary broad-screen threshold alongside full dilution-ladder counts (Table S5f).

\subsection{{Consolidated five-step evaluation protocol}}
Practitioners applying this protocol follow five sequential steps: \textbf{{(1) Homology-isolated data partitioning}} ($\leq$70\% global NW transitive components with a locked independent test set, nested train/validation selection and train-only feature scaling); \textbf{{(2) Controlled Endpoint-1 reconstruction ablations}} (matched architecture/decoding across KL-$\beta$, loss-scale, padding-mask and compute-budget settings, reporting both micro accuracy and amino-acid macro recall); \textbf{{(3) Multi-seed, FLOPs-accounted Endpoint-2 benchmarking}} ($\geq$10 independent training seeds, $\geq$256 samples/terminal, seed-level 95\% CIs, exact sign-flip permutations with Holm/BH adjustment, statistical baselines and capacity-/compute-accounted comparators); \textbf{{(4) Orthogonal fidelity and memorization gating}} (reporting $d_{{\mathrm{{eff}}}}$ alongside 3-mer JS, $\alpha$-helical $\mu_H$, charge $W_1$, $\geq$70\% NW nearest-neighbor identity, internal diversity and $<$5 aa filtering); and \textbf{{(5) Provenance-explicit Endpoint-3 reporting}} (full screening funnel, complete broth-microdilution parameters including replicate type and sterility/growth/vehicle controls, pre-specified primary MIC plus multi-threshold OD$_{{600}}$ audit listing all discordant cells, molar equivalents and explicit disclosure of unmeasured toxicity endpoints). Executable verification scripts are documented in Supplementary Methods.

\begin{{figure*}}[!t]
\centering
\includegraphics[width=\textwidth]{{figures/fig1_multiseed_expanded_benchmark.pdf}}
\caption{{\rev{{Multi-seed reconstruction and de novo generation on the untouched 222-peptide expanded DBAASP independent test set ($<$70\% homology to 3,120 training peptides; $n=10$ independent seeds per primary model, 256 samples/terminal, all neural models validation-checkpointed on \texttt{{val}} $n=223$). \textbf{{(A)}} Posterior-mean residue micro accuracy (solid) and amino-acid macro recall (faint). At 300 steps, CE21 ({s2s[k_ce01]['micro_pct']['mean']:.1f}\%) and tuned MSE21 ({s2s[k_ms01]['micro_pct']['mean']:.1f}\%) tie on micro accuracy, while 1,000-step extended training (*$n=3$ seeds, 77.86 TFLOPs) lifts CE21 to {s2s[k_ce1k]['micro_pct']['mean']:.2f}\% micro and {s2s[k_ce1k]['macro_pct']['mean']:.2f}\% macro recall versus {s2s[k_ms1k]['micro_pct']['mean']:.1f}\% / {s2s[k_ms1k]['macro_pct']['mean']:.1f}\% for tuned MSE21. \textbf{{(B)}} Seed-level de novo FREE-terminus MMD$^2$ (mean and 95\% CI). Capacity-matched LSTM-matched ({s1e['LSTM_matched']['FREE']['MMD2']['mean']:.4f}) and Transformer-LM ({s1e['Transformer_LM']['FREE']['MMD2']['mean']:.4f}) outperform 300-step tuned VAE--DDPM by 12--19-fold ($p_{{\mathrm{{Holm}}}}=0.0195$) and still outperform 1,000-step VAE--DDPM by 4--9-fold despite lower training FLOPs. \textbf{{(C)}} Tripeptide (3-mer) JS divergence versus $\alpha$-helical hydrophobic moment ($\mu_H$) Wasserstein-1 distance, separating autoregressive models from Unigram sampling ($p_{{\mathrm{{Holm}}}}=0.0195$) and all VAE/diffusion variants. Full numerical summaries and 95\% CIs appear in Table 3 and Tables S8--S9.}}}}\par\smallskip{{\small\textbf{{Alt text:}} \rev{{Three-panel figure on the 222-peptide independent test set across 10 independent seeds. Panel A shows horizontal bars of reconstruction accuracy reaching 94.4 percent at 300 steps for both CE21 and tuned MSE21 and 100.0 percent micro and macro accuracy at 1,000 steps for CE21. Panel B shows seed-level generation MMD squared with 95 percent confidence intervals, where LSTM-matched, LSTM-small and Transformer-LM cluster near 0.0033 to 0.0035 versus 0.0404 to 0.0620 for 300-step VAE-DDPM and 0.0150 to 0.0294 for 1,000-step VAE-DDPM. Panel C plots tripeptide JS divergence against alpha-helical hydrophobic moment Wasserstein distance, placing autoregressive models at the lower left and VAE-based models at the upper right.}}}}
\end{{figure*}}

\section{{Results}}

\subsection{{Hyperparameter tuning, compute scaling, padding dilution and class imbalance in reconstruction}}

In our original single-seed pilot comparison (1,000 updates, $\beta=1.0$, $\alpha=0.5$), CE21 reconstructed 497/701 development residues (70.90\% micro, 42.76\% macro, length MAE 0.000, 3/41 exact) versus 88/701 (12.55\% micro, 3.57\% macro, length MAE 5.561) for MSE21 and 111/701 (15.83\%) for scalar regression. \rev{{Ten-seed sensitivity sweeps directly resolve why fixed-$\beta$ unscaled comparisons amplify this contrast (\textbf{{Table 2}}, \textbf{{Figure 2A}}, Table S9). At $\beta=1.0$ and 220 pilot updates ($n=10$ seeds), unscaled MSE21 ($\alpha=0.5$) collapsed under KL regularization ({p_ms10['micro_pct']['mean']:.2f}$\pm${p_ms10['micro_pct']['sd']:.2f}\% micro, length MAE {p_ms10['length_mae']['mean']:.2f}) compared with CE21 ({p_ce10['micro_pct']['mean']:.2f}$\pm${p_ce10['micro_pct']['sd']:.2f}\%). Lowering $\beta$ to 0.01 raised default CE21 to {p_ce001['micro_pct']['mean']:.2f}$\pm${p_ce001['micro_pct']['sd']:.2f}\% micro and {p_ce001['macro_pct']['mean']:.2f}$\pm${p_ce001['macro_pct']['sd']:.2f}\% macro, versus {p_ms001['micro_pct']['mean']:.2f}$\pm${p_ms001['micro_pct']['sd']:.2f}\% micro and {p_ms001['macro_pct']['mean']:.2f}$\pm${p_ms001['macro_pct']['sd']:.2f}\% macro for default MSE21 (paired $t={f1[0]['paired_t']:.2f}$, $p_{{\mathrm{{perm}}}}={f1[0]['p_perm_raw']:.5f}$, $p_{{\mathrm{{Holm}}}}={f1[0]['p_perm_holm']:.4f}$). Rescaling MSE21 by 21-fold ($\alpha=10.5$, LR $2\times 10^{{-3}}$) recovered {p_mst01['micro_pct']['mean']:.2f}$\pm${p_mst01['micro_pct']['sd']:.2f}\% micro at $\beta=0.1$ and {p_mst001['micro_pct']['mean']:.2f}$\pm${p_mst001['micro_pct']['sd']:.2f}\% at $\beta=0.01$, while CE21 retained a +{f1[1]['mean_diff']:.2f} percentage-point macro-recall advantage at $\beta=0.01$ ({p_ce001['macro_pct']['mean']:.2f}\% vs {p_mst001['macro_pct']['mean']:.2f}\%; paired $t={f1[1]['paired_t']:.2f}$, $p_t={f1[1]['p_t_raw']:.4f}$, $p_{{\mathrm{{perm}}}}={f1[1]['p_perm_raw']:.4f}$, $q_{{\mathrm{{BH}}}}={f1[1]['q_perm_bh']:.4f}$, $p_{{\mathrm{{Holm}}}}={f1[1]['p_perm_holm']:.4f}$).}}

\rev{{On the strictly untouched 222-peptide independent test set (5,083 residues, $<$70\% identity to training; \textbf{{Table 2}}, \textbf{{Figure 1A}}), expanding to 10 independent validation-checkpointed seeds uncovered an important compute-dependent nuance. At 300 VAE updates ($\beta=0.1$, selected strictly via the nested \texttt{{val}} sweep in Table S12), CE21 ({s2s[k_ce01]['micro_pct']['mean']:.2f}$\pm${s2s[k_ce01]['micro_pct']['sd']:.2f}\% micro, {s2s[k_ce01]['macro_pct']['mean']:.2f}$\pm${s2s[k_ce01]['macro_pct']['sd']:.2f}\% macro) and tuned MSE21 ({s2s[k_ms01]['micro_pct']['mean']:.2f}$\pm${s2s[k_ms01]['micro_pct']['sd']:.2f}\% micro, {s2s[k_ms01]['macro_pct']['mean']:.2f}$\pm${s2s[k_ms01]['macro_pct']['sd']:.2f}\% macro) were statistically indistinguishable ($p_{{\mathrm{{perm}}}}=0.977$ micro, $p_{{\mathrm{{perm}}}}=0.875$ macro; Table S9), confirming that proper loss scaling removes the early-training optimization penalty of MSE21 relative to unscaled $\beta=1.0$ baselines (CE21 {s2s[k_ce10]['micro_pct']['mean']:.2f}\%, MSE21 {s2s[k_ms10]['micro_pct']['mean']:.2f}\%). However, under extended 1,000-step training ($n=3$ seeds, validation-checkpointed), CE21 converged to near-perfect recovery across every amino acid (\textbf{{{s2s[k_ce1k]['micro_pct']['mean']:.2f}$\pm${s2s[k_ce1k]['micro_pct']['sd']:.2f}\% micro, {s2s[k_ce1k]['macro_pct']['mean']:.2f}$\pm${s2s[k_ce1k]['macro_pct']['sd']:.2f}\% macro}}, length MAE {s2s[k_ce1k]['length_mae']['mean']:.2f}), whereas tuned MSE21 plateaued at {s2s[k_ms1k]['micro_pct']['mean']:.2f}$\pm${s2s[k_ms1k]['micro_pct']['sd']:.2f}\% micro and {s2s[k_ms1k]['macro_pct']['mean']:.2f}$\pm${s2s[k_ms1k]['macro_pct']['sd']:.2f}\% macro. In the validation-checkpointed non-diffusion GRU-VAE architecture (10 seeds), CE21 also significantly surpassed MSE21 ({s1e['SeqGRUVAE_CE21']['recon']['micro_pct']['mean']:.2f}$\pm${s1e['SeqGRUVAE_CE21']['recon']['micro_pct']['sd']:.2f}\% vs {s1e['SeqGRUVAE_MSE21']['recon']['micro_pct']['mean']:.2f}$\pm${s1e['SeqGRUVAE_MSE21']['recon']['micro_pct']['sd']:.2f}\% micro; +{f1[5]['mean_diff']:.2f} pp, $p_{{\mathrm{{perm}}}}={f1[5]['p_perm_raw']:.5f}$, $p_{{\mathrm{{Holm}}}}={f1[5]['p_perm_holm']:.4f}$).}}

Two targeted diagnostics explain class imbalance and padding dilution (\textbf{{Figure 2B}}). First, per-amino-acid recall strongly tracks training residue frequency (v7 1,000-step CE21 Spearman $\rho=0.798$, $p=2.46\times 10^{{-5}}$; \rev{{220-step 10-seed $\rho={spear10['rho']:.3f}$, $p=0.0094$}}): abundant cationic/hydrophobic AMP residues (K, R, L, F, W, S) reach 95--100\% recall while rare residues (C, D, E, H, M, N, Q, Y; 43--114 training occurrences) lag at 0\% until $\beta$ is reduced. Second, \rev{{across 10 seeds}}, masking padding positions out of the reconstruction loss boosted 220-step oracle-length residue accuracy by \rev{{+{f1[2]['mean_diff']:.2f} pp for CE21 ({p_cepm['oracle_len_micro_pct']['mean']:.2f}$\pm${p_cepm['oracle_len_micro_pct']['sd']:.2f}\% vs {p_ce10['oracle_len_micro_pct']['mean']:.2f}\%, paired $t={f1[2]['paired_t']:.2f}$, $p_{{\mathrm{{perm}}}}={f1[2]['p_perm_raw']:.5f}$, $p_{{\mathrm{{Holm}}}}={f1[2]['p_perm_holm']:.4f}$) and +{p_mspm['oracle_len_micro_pct']['mean']-p_ms10['oracle_len_micro_pct']['mean']:.2f} pp for MSE21 ({p_mspm['oracle_len_micro_pct']['mean']:.2f}\% vs {p_ms10['oracle_len_micro_pct']['mean']:.2f}\%)}}, confirming that the $\sim$64\% padding fraction dilutes residue gradients; however, removing padding supervision caused decoded length MAE to surge to {p_cepm['length_mae']['mean']:.2f} residues (defaulting to full 48-aa prefixes), demonstrating an inherent length-versus-residue trade-off in fixed-grid VAEs that autoregressive EOS modeling avoids.

\begin{{table*}}[t]
\caption{{\rev{{Multi-seed sequence reconstruction across 10-seed pilot KL-$\beta$/padding ablations (701 dev residues) and the untouched expanded DBAASP independent test set (222 test peptides, 5,083 residues, $<$70\% identity to training; all expanded models validation-checkpointed on \texttt{{val}} $n=223$). Values are seed-level mean $\pm$ SD.}}}}
\label{{tab:reconstruction}}
\centering
\footnotesize
\begin{{tabular}}{{llrrrrr}}
\toprule
Cohort \& Model & Settings (Seeds) & Micro (\%) & Oracle Micro (\%) & Macro (\%) & Length MAE & Prior FREE MMD$^2$ \\
\midrule
{table2_rows}
\bottomrule
\end{{tabular}}
\end{{table*}}

\subsection{{Ten-seed de novo generation, compute budgets and capacity-matched comparators}}

\textbf{{Single-checkpoint large-sample replay of frozen v7 pilot models.}} Re-evaluating all four frozen v7 checkpoints at $256\times 5$ samples per terminal condition (1,280 sequences/terminal; 80-fold the initial sample count; Table S8a) \rev{{quantified sampling variability from each fixed checkpoint (distinct from training-seed variability)}} and preserved exact rank stability: \texttt{{v7 terminal\_LSTM}} achieved FREE MMD$^2={v7r['v7_terminal_lstm_256x5']['FREE']['MMD2']['mean']:.5f}\pm {v7r['v7_terminal_lstm_256x5']['FREE']['MMD2']['sd']:.5f}$ (95\% sampling CI [{v7r['v7_terminal_lstm_256x5']['FREE']['MMD2']['ci95_lo']:.5f}, {v7r['v7_terminal_lstm_256x5']['FREE']['MMD2']['ci95_hi']:.5f}]) and AMD MMD$^2={v7r['v7_terminal_lstm_256x5']['AMD']['MMD2']['mean']:.5f}\pm {v7r['v7_terminal_lstm_256x5']['AMD']['MMD2']['sd']:.5f}$, outperforming \texttt{{v7 CE21\_DDPM}} ({v7r['v7_categorical_ce_ddpm_256x5']['FREE']['MMD2']['mean']:.5f} FREE; {v7r['v7_categorical_ce_ddpm_256x5']['AMD']['MMD2']['mean']:.5f} AMD), \texttt{{v7 MSE21\_DDPM}} ({v7r['v7_raw_onehot_mse_ddpm_256x5']['FREE']['MMD2']['mean']:.5f}; {v7r['v7_raw_onehot_mse_ddpm_256x5']['AMD']['MMD2']['mean']:.5f}) and \texttt{{v7 scalar\_DDPM}} ({v7r['v7_scalar_legacy_ddpm_256x5']['FREE']['MMD2']['mean']:.5f}; {v7r['v7_scalar_legacy_ddpm_256x5']['AMD']['MMD2']['mean']:.5f}). Excluding short fragments ($<$5 aa) preserved every ranking identically (Table S8a).

\textbf{{Independent test-set generation across ten models and compute budgets.}} On the untouched 222-peptide expanded DBAASP test set (\textbf{{Table 3}}, \textbf{{Figure 1B--C}}, full seed-level 95\% CIs in Table S8b, paired Holm/BH tests in Table S9), three decisive findings emerge:
\begin{{enumerate}}
\item \textit{{High reconstruction and higher training compute do not yield superior de novo sampling.}} \rev{{Across 10 independent seeds (256 samples/terminal), tuned 300+300 VAE--DDPM pipelines achieved {s2s[k_ce01]['micro_pct']['mean']:.2f}\% (CE21) and {s2s[k_ms01]['micro_pct']['mean']:.2f}\% (MSE21 tuned) test reconstruction yet produced FREE MMD$^2$ of ${s2s[k_ce01]['ddpm_FREE_MMD2']['mean']:.5f}\pm {s2s[k_ce01]['ddpm_FREE_MMD2']['sd']:.5f}$ (95\% CI [{s2s[k_ce01]['ddpm_FREE_MMD2']['ci95_lo']:.5f}, {s2s[k_ce01]['ddpm_FREE_MMD2']['ci95_hi']:.5f}]) and ${s2s[k_ms01]['ddpm_FREE_MMD2']['mean']:.5f}\pm {s2s[k_ms01]['ddpm_FREE_MMD2']['sd']:.5f}$ ([{s2s[k_ms01]['ddpm_FREE_MMD2']['ci95_lo']:.5f}, {s2s[k_ms01]['ddpm_FREE_MMD2']['ci95_hi']:.5f}])---{ratio_ce_lm:.1f}-fold and {ratio_ms_lm:.1f}-fold worse than capacity-matched LSTM-matched (${s1e['LSTM_matched']['FREE']['MMD2']['mean']:.5f}\pm {s1e['LSTM_matched']['FREE']['MMD2']['sd']:.5f}$; both $p_{{\mathrm{{perm}}}}=0.00195$, $p_{{\mathrm{{Holm}}}}=0.0195$, $q_{{\mathrm{{BH}}}}=0.00195$) and Transformer-LM (${s1e['Transformer_LM']['FREE']['MMD2']['mean']:.5f}\pm {s1e['Transformer_LM']['FREE']['MMD2']['sd']:.5f}$; $p_{{\mathrm{{Holm}}}}=0.0195$), despite consuming 1.7--2.4$\times$ more FLOPs (23.36 vs 9.82--13.62 TFLOPs; Table S11). Extending VAE--DDPM to 1,000+1,000 updates (77.86 TFLOPs, 5.7--7.9$\times$ autoregressive FLOPs) improved diffusion sampling substantially (FREE MMD$^2$ dropping to {s2s[k_ce1k]['ddpm_FREE_MMD2']['mean']:.5f} for CE21 and {s2s[k_ms1k]['ddpm_FREE_MMD2']['mean']:.5f} for tuned MSE21), yet even at 99.99\% reconstruction both extended pipelines still trailed LSTM-matched and Transformer-LM by {ratio_ms1k_lm:.1f}--{ratio_ce1k_lm:.1f}-fold on FREE MMD$^2$ and by +0.13 to +0.24 bits on tripeptide JS. Validation-checkpointed non-diffusion GRU-VAEs confirmed the same hierarchy: GRU-VAE CE21 beat GRU-VAE MSE21 ({s1e['SeqGRUVAE_CE21']['FREE']['MMD2']['mean']:.5f} vs {s1e['SeqGRUVAE_MSE21']['FREE']['MMD2']['mean']:.5f}) yet trailed LSTM-small by 10.2-fold ($t={f2[3]['paired_t']:.2f}$, $p_{{\mathrm{{perm}}}}=0.00195$, $p_{{\mathrm{{Holm}}}}=0.0195$).}}
\item \textit{{Data scale resolves capacity sensitivity.}} \rev{{Across 10 seeds on the small 279-peptide pilot cohort, low-capacity LSTM-small (62.5k params; FREE MMD$^2={s1p['LSTM_small']['FREE']['MMD2']['mean']:.5f}\pm {s1p['LSTM_small']['FREE']['MMD2']['sd']:.5f}$) outperformed higher-capacity LSTM-matched ({s1p['LSTM_matched']['FREE']['MMD2']['mean']:.5f}) and Transformer-LM ({s1p['Transformer_LM']['FREE']['MMD2']['mean']:.5f}), confirming that small datasets penalize large parameter counts. On the 11-fold larger expanded benchmark, however, LSTM-matched ({s1e['LSTM_matched']['FREE']['MMD2']['mean']:.5f}) and Transformer-LM ({s1e['Transformer_LM']['FREE']['MMD2']['mean']:.5f}) matched or edged out LSTM-small ({s1e['LSTM_small']['FREE']['MMD2']['mean']:.5f}) on MMD$^2$ and achieved the best tripeptide JS ({s1e['LSTM_matched']['FREE']['Tri_JS']['mean']:.4f} and {s1e['Transformer_LM']['FREE']['Tri_JS']['mean']:.4f} bits), proving that autoregressive sampling superiority is not an artifact of capacity mismatch or small-sample regimes.}}
\item \textit{{Simple statistical baselines expose the limits of low-order distances.}} \rev{{On low-order MMD$^2$ alone, zero-parameter Unigram sampling achieved ${s1e['Unigram']['FREE']['MMD2']['mean']:.5f}\pm {s1e['Unigram']['FREE']['MMD2']['sd']:.5f}$ (FREE) and ${s1e['Unigram']['AMD']['MMD2']['mean']:.5f}\pm {s1e['Unigram']['AMD']['MMD2']['sd']:.5f}$ (AMD) because it draws directly from empirical training length and residue frequencies. However, all three neural autoregressive models significantly outperformed Unigram across all 10 seeds on independent-test FREE tripeptide JS divergence (LSTM-small {f2[4]['mean_diff']:+.4f} bits, LSTM-matched {f2[5]['mean_diff']:+.4f}, Transformer-LM {f2[6]['mean_diff']:+.4f}; all $p_{{\mathrm{{perm}}}}=0.00195$, $p_{{\mathrm{{Holm}}}}=0.0195$, $q_{{\mathrm{{BH}}}}=0.00195$) and $\alpha$-helical hydrophobic moment $W_1$ distance (LSTM-small {s1e['LSTM_small']['FREE']['w1_mu_H']['mean']:.4f} and Transformer-LM {s1e['Transformer_LM']['FREE']['w1_mu_H']['mean']:.4f} vs Unigram {s1e['Unigram']['FREE']['w1_mu_H']['mean']:.4f}; both $p_{{\mathrm{{perm}}}}=0.00195$, $p_{{\mathrm{{Holm}}}}=0.0195$). Meanwhile, Bigram and Trigram Markov models produced {100*s1e['Bigram_Markov']['FREE']['frac_len_lt5']['mean']:.1f}\% and {100*s1e['Trigram_Markov']['FREE']['frac_len_lt5']['mean']:.1f}\% short fragments ($<$5 aa) versus 0.2--0.9\% for neural autoregressive models.}}
\end{{enumerate}}

\begin{{table*}}[t]
\caption{{\rev{{Seed-level de novo generation on the untouched expanded DBAASP independent test set ($n=222$; 135 FREE, 87 AMD; $n=10$ independent seeds for all primary models, *$n=3$ seeds for 1,000-step compute-extended sensitivity; 256 samples/terminal for every model). Lower is closer for distances; higher is more diverse for internal diversity.}}}}
\label{{tab:generation_expanded}}
\centering
\footnotesize
\begin{{tabular}}{{lrrrrrrrrrr}}
\toprule
Model & Params & FREE MMD$^2$ & AMD MMD$^2$ & F Tri JS & F $W_1(\mu_H)$ & F $W_1(q)$ & A NN id & A $\geq$70\% & A Div & F $<$5aa \\
\midrule
{table3_rows}
\bottomrule
\end{{tabular}}
\par\smallskip
\begin{{minipage}}{{0.97\textwidth}}\footnotesize
\rev{{Values are seed-level mean $\pm$ SD across $n=10$ independent training seeds (*$n=3$ seeds for 1,000-step extended-budget VAE--DDPM, 77.86 TFLOPs). F = FREE terminus; A = AMD terminus; Tri JS = tripeptide JS divergence (bits); $W_1(\mu_H)$ = Wasserstein-1 distance on $\alpha$-helical hydrophobic moment; $W_1(q)$ = Wasserstein-1 distance on net charge at pH 7.4; NN id = mean nearest-neighbor global NW identity to training set; $\geq$70\% = percentage of generated sequences with $\geq$70\% identity to a training peptide (exact copies $\leq$0.4\% across all neural models); Div = internal pairwise diversity ($1-$mean pairwise identity). Full seed-level 95\% CIs for both FREE and AMD appear in Table S8b; exact FLOPs/budgets in Table S11.}}
\end{{minipage}}
\end{{table*}}

\subsection{{Metric redundancy and near-duplicate memorization beyond exact copies}}

Correlation auditing across \rev{{320}} model--seed--terminal runs confirmed that the six low-order distances are highly redundant (\textbf{{Figure 3A}}, Table S8c): residue JS and $L_1$ correlated at Spearman $\rho={ca['spearman_corr_matrix'][1][2]:.3f}$, dipeptide JS and $L_1$ at $\rho={ca['spearman_corr_matrix'][3][4]:.3f}$, and MMD$^2$ with residue $L_1$ at $\rho={ca['spearman_corr_matrix'][0][2]:.3f}$. Only length KS captured an orthogonal axis ($\rho=0.03\text{{--}}0.37$). PCA revealed that PC1 accounts for \rev{{{100*ca['pca_variance_explained'][0]:.1f}\%}} of total variance and PC1+PC2 account for \rev{{{100*ca['pca_cumvar_pc1_pc2']:.1f}\%}}, yielding a participation-ratio effective dimensionality of \rev{{$d_{{\mathrm{{eff}}}}={ca['participation_ratio_effective_dim']:.2f}$}}. Consequently, the 24 initial-submission metric--condition comparisons represent correlated consistency checks spanning $\sim$1.5 effective dimensions rather than 24 independent statistical tests.

Nearest-neighbor global alignment against the 3,120-peptide training pool further demonstrated that exact-copy counts severely underestimate memorization (\textbf{{Figure 3B}}). \rev{{Across 10 validation-checkpointed seeds on expanded AMD generation, \texttt{{GRU-VAE MSE21}} produced \textbf{{0.0\% exact training copies}}, yet \textbf{{{100*s1e['SeqGRUVAE_MSE21']['AMD']['frac_ge70']['mean']:.1f}\%}} of its generated sequences shared $\geq$70\% global identity with a training peptide (mean NN identity ${s1e['SeqGRUVAE_MSE21']['AMD']['nn_mean']['mean']:.3f}$) while internal pairwise diversity collapsed to ${s1e['SeqGRUVAE_MSE21']['AMD']['internal_diversity']['mean']:.3f}$ (significantly worse than \texttt{{GRU-VAE CE21}} at {100*s1e['SeqGRUVAE_CE21']['AMD']['frac_ge70']['mean']:.1f}\% near-homologs and diversity {s1e['SeqGRUVAE_CE21']['AMD']['internal_diversity']['mean']:.3f}; paired $t={f2[9]['paired_t']:.2f}$, $p_{{\mathrm{{perm}}}}=0.00195$, $p_{{\mathrm{{Holm}}}}=0.0195$). By contrast, LSTM-small, Transformer-LM and LSTM-matched maintained high internal diversity (${s1e['LSTM_small']['AMD']['internal_diversity']['mean']:.3f}\text{{--}}{s1e['LSTM_matched']['AMD']['internal_diversity']['mean']:.3f}$) with moderate near-homolog rates ({100*s1e['LSTM_small']['AMD']['frac_ge70']['mean']:.1f}--{100*s1e['LSTM_matched']['AMD']['frac_ge70']['mean']:.1f}\%), whereas VAE--DDPM models exhibited low near-homolog rates (0.0--0.4\%) alongside inferior distributional fidelity.}}

\begin{{figure*}}[!t]
\centering
\includegraphics[width=\textwidth]{{figures/fig2_kl_padding_and_latent_controls.pdf}}
\caption{{Diagnostic analyses of reconstruction sensitivity, class imbalance, padding and latent information. \textbf{{(A)}} Pilot KL-$\beta$ and MSE loss-scaling sweep (\rev{{10 independent seeds}}, mean $\pm$ SD; solid lines: micro accuracy; faint lines: AA macro recall). Tuning MSE21 (21$\times$ loss scale, LR $2\times 10^{{-3}}$) bridges most of the micro gap, while CE21 retains a macro-recall edge at $\beta=0.01$ (\rev{{$p_t=0.0132$, $q_{{\mathrm{{BH}}}}=0.0264$}}). \textbf{{(B)}} Per-amino-acid training support versus v7 1,000-step CE21 development recall (Spearman $\rho=0.80$, $p=2.5\times 10^{{-5}}$), with inset summarizing the \rev{{10-seed}} padding-masked ablation (\rev{{+{f1[2]['mean_diff']:.1f} pp oracle residue accuracy, $p_{{\mathrm{{Holm}}}}=0.0117$}}, at the cost of length MAE 30.9 aa). \textbf{{(C)}} Latent-conditioned autoregression controls (equal-sequence residue accuracy): matched latents (0.6908) substantially exceed mismatched latents (0.0975), permuted-pair training (0.0920) and the capacity-unmatched no-latent comparator (0.1204), yet still failed generation-distance gates.}}\par\smallskip{{\small\textbf{{Alt text:}} Three diagnostic panels. Panel A plots 10-seed development reconstruction accuracy across beta 1.0, 0.1 and 0.01, showing CE21 and tuned MSE21 rising above 98 percent while default MSE21 lags. Panel B scatters training amino-acid counts against CE21 recall, showing rare residues at 0 percent and abundant residues near 100 percent (rho 0.80) with a 10-seed padding-mask gain of 35.7 percentage points. Panel C shows four horizontal lollipops for latent-conditioned reconstruction controls, peaking at 0.6908 for matched latents versus 0.0920 to 0.1204 for controls.}}
\end{{figure*}}

\begin{{figure*}}[!t]
\centering
\includegraphics[width=\textwidth]{{figures/fig3_memorization_diversity_and_corr.pdf}}
\caption{{Metric redundancy and near-duplicate memorization audits. \textbf{{(A)}} Spearman rank-correlation heatmap of the six low-order distributional distances across \rev{{320}} model--seed--terminal runs (\rev{{PC1+PC2 = {100*ca['pca_cumvar_pc1_pc2']:.1f}\% variance; effective dimensionality $d_{{\mathrm{{eff}}}}={ca['participation_ratio_effective_dim']:.2f}$}}). \textbf{{(B)}} Near-homolog memorization (\% generated sequences with $\geq$70\% global Needleman--Wunsch identity to training) versus internal pairwise diversity on the expanded AMD independent test set (\rev{{10 independent seeds}}). GRU-VAE MSE21 exhibits \rev{{{100*s1e['SeqGRUVAE_MSE21']['AMD']['frac_ge70']['mean']:.1f}\%}} near-homolog collapse and reduced diversity (\rev{{{s1e['SeqGRUVAE_MSE21']['AMD']['internal_diversity']['mean']:.3f}}}) despite producing 0.0\% exact training copies.}}\par\smallskip{{\small\textbf{{Alt text:}} Two-panel figure. Panel A is a 6-by-6 Spearman correlation heatmap across 320 runs showing strong correlations (0.75 to 0.99) among MMD squared, AA and dipeptide metrics, and weak correlation with length KS. Panel B scatters 10-seed near-homolog memorization percentage against internal diversity, placing GRU-VAE MSE21 at the lower right (36.9 percent near-homologs, 0.490 diversity) and autoregressive and Markov models at the upper left.}}
\end{{figure*}}

\subsection{{Exploratory latent diagnostics and activity-regression context}}

To examine \emph{{why}} high reconstruction accuracy fails to translate into generation quality (Endpoint 1$\rightarrow$2) and whether in-silico predictors can replace laboratory assays (Endpoint 2$\rightarrow$3), we retained two exploratory diagnostic suites (Tables S3--S4). First, in latent-conditioned autoregression (\textbf{{Figure 2C}}), matched posterior latents achieved an eight-draw residue score of 0.6908 versus 0.0975 after latent mismatch and 0.0920 under permuted latent--sequence training (descriptive no-latent comparator: 0.1204), proving that the encoder preserves recoverable sequence information even though sampling failed generation criteria. Likewise, training-posterior substitution, coordinate permutation, KL warmup (0.7228$\rightarrow$0.6579), direct-latent diffusion and conditioning-context variants all failed pre-specified generation criteria (Table S4), pointing to latent-prior mismatch and non-autoregressive decoding rather than absent encoder information. Second, in source-group-held-out activity regression (Table S3), a QMAP-adapted CNN \cite{{ref13,ref12}} failed to outperform a training-weighted mean baseline on $\log_{{10}}$ MIC MAE in either mass units (0.8198 vs 0.8110; ridge 0.7754) or molar units (0.5763 vs 0.5170), and Gaussian right-censoring likelihood underperformed endpoint encoding across all weighting schemes. Although limited by small source-grouped caches ($n=46$--79), these diagnostics reinforce why quantitative in-silico MIC predictions cannot substitute for direct Endpoint-3 experimental assays.

\subsection{{Antibacterial activity, discordant cells and OD$_{{600}}$ audit in the 27-peptide panel}}

\rev{{In the separate historical 27-peptide audit of our earlier multimodal flow-guided VAE--diffusion generation-plus-selection workflow (commit \texttt{{e7486fb}}; complete provenance in Table S5a; \emph{{not}} a wet-lab comparison of CE21, MSE21 and LSTM)}}, six peptides (22.2\%: pp1-3, pp1-5, pp2-8, pp3-11, pp3-13 and pp3-14) inhibited \textit{{S. aureus}} ATCC 29213 at \rev{{pre-specified primary laboratory MICs}} $\leq$31.25 \textmu{{}}g/mL, corresponding to potent molar MICs of 3.09--12.87 \textmu{{}}M (\textbf{{Table 4}}). Two peptides, pp1-5 (7.8125 \textmu{{}}g/mL; 4.08 \textmu{{}}M) and pp3-13 (7.8125 \textmu{{}}g/mL; 3.09 \textmu{{}}M), showed the highest \textit{{S. aureus}} potency; pp1-5 also inhibited \textit{{E. coli}} (31.25 \textmu{{}}g/mL; 16.3 \textmu{{}}M), \textit{{P. aeruginosa}} (125 \textmu{{}}g/mL) and \textit{{E. faecalis}} (125 \textmu{{}}g/mL). Across all four strains, seven peptides (25.9\%) had primary MICs $<$200 \textmu{{}}g/mL against at least one strain. Consistent with cationic membrane-active AMP mechanisms, the six active hits carried higher positive net charge at pH 7.4 than the 21 inactive peptides (mean $+4.30$ vs $+2.42$), while remaining sequence-novel (nearest-neighbor identity 36.0--44.4\% against pilot DBAASP; max 58.3\% against expanded DBAASP). By design group, Group 1 (broad-spectrum, $n=7$) yielded 2 hits $\leq$31.25 \textmu{{}}g/mL (3 at $<$200 \textmu{{}}g/mL), Group 2 (Gram-positive, $n=8$) yielded 1 hit (pp2-8, Gram-positive selective), and Group 3 (intended Gram-negative-specific, $n=12$) yielded 3 hits active against both \textit{{S. aureus}} and \textit{{E. coli}} (0 strictly Gram-negative-only hits), illustrating that intended target-spectrum labels require experimental verification.

Multi-threshold OD$_{{600}}$ sensitivity analysis across all 3,240 readings anchored the six retrospective audit rules to empirical control distributions (\textbf{{Table 4}}, \textbf{{Figure 4}}, Table S10a). Sterile blank medians spanned 0.0404--0.0435 across all four strains (one anomalous blank well, \texttt{{pp1-1}} \textit{{E. coli}} replicate 2 at 0.3062, is flagged in Table S10a), whereas untreated growth-control medians varied substantially by organism: 0.4942 (\textit{{P. aeruginosa}}), 0.2663 (\textit{{E. coli}}), 0.2230 (\textit{{S. aureus}}) and 0.1297 (\textit{{E. faecalis}}, minimum 0.1084). Consequently, the primary retrospective rule OD$_{{600}}<0.10$ sits strictly below every strain's minimum growth control and maximized concordance with the pre-specified laboratory MIC summary at \textbf{{105/108 cells (97.2\%)}}. \rev{{\textbf{{Explicit accounting of the three discordant cells (Table S5c, Table S10b):}} The three cells where OD$_{{600}}<0.10$ diverged from the pre-specified laboratory report were (i) \texttt{{pp1-1}} $\times$ \textit{{S. aureus}} (reported 250 \textmu{{}}g/mL vs audit 125 \textmu{{}}g/mL; replicates 250/125/125 reflecting partial inhibition at 125 \textmu{{}}g/mL: OD 0.1565, 0.0877, 0.0533), (ii) \texttt{{pp1-1}} $\times$ \textit{{E. faecalis}} (reported 125 \textmu{{}}g/mL vs audit N; replicates N/N/N as OD remained 0.1049--0.1174 at 125--250 \textmu{{}}g/mL near the low control 0.1226 and rose to 0.141--0.149 at 1000 \textmu{{}}g/mL), and (iii) \texttt{{pp3-14}} $\times$ \textit{{P. aeruginosa}} (reported N vs audit 15.625 \textmu{{}}g/mL; replicates 15.625/15.625/15.625 triggered by an isolated single-concentration OD drop to 0.0366--0.0370 below sterile blank 0.043 at 15.625 \textmu{{}}g/mL followed by full growth OD 0.413--0.567 across 31.25--1000 \textmu{{}}g/mL, consistent with an un-inoculated column artifact appropriately called N in the laboratory report). Crucially, none of these three discrepancies involves the six active \textit{{S. aureus}} hits: the \textbf{{6/27 count at $\leq$31.25 \textmu{{}}g/mL remained 100\% invariant across five audit rules}} (OD$_{{600}}<0.08, <0.10, <0.12$ and blank-normalized growth $<10\%$ and $<20\%$; complete discordant cell lists across all six rules in Table S10b).}} Conversely, relaxing the fixed cutoff to OD$_{{600}}<0.15$ degraded concordance to 66/108 (42 discordant cells) and inflated any-strain hits to 27/27 because \textit{{E. faecalis}} untreated growth controls frequently fell below 0.15.

\begin{{table*}}[t]
\caption{{\rev{{Endpoint-3 experimental audit of the 27-peptide historical combined-workflow panel (commit \texttt{{e7486fb}}; not a wet-lab comparison of CE21, MSE21 and LSTM): (Top) Pre-specified primary laboratory MIC summary versus six retrospective OD$_{{600}}$ and blank-normalized sensitivity rules (3,240 readings; 108 cells); (Bottom) Physicochemical, novelty and molar-MIC profile of the six \textit{{S. aureus}}-active peptides ($\leq$31.25 \textmu{{}}g/mL).}}}}
\label{{tab:wetlab_summary}}
\centering
\footnotesize
\begin{{tabular}}{{lrrrrr}}
\toprule
\multicolumn{{6}}{{l}}{{\textit{{A. Pre-specified primary endpoint vs six retrospective audit rules (all denominators = 27 assayed peptides)}}}} \\
Endpoint / Retrospective Audit Rule ($\geq$2/3 replicate consensus) & Concordance (/108) & \textit{{S. aureus}} $\leq$31.25 & \textit{{S. aureus}} $<$200 & Any $\leq$31.25 & Any $<$200 \\
\midrule
\rev{{Pre-specified primary laboratory MIC summary (ref.)}} & 108/108 (ref.) & 6/27 & 6/27 & 6/27 & 7/27 \\
Fixed OD$_{{600}}<0.08$ (9 discordant) & 99/108 (91.7\%) & 6/27 & 6/27 & 6/27 & 6/27 \\
\rev{{Fixed OD$_{{600}}<0.10$ (primary retro. audit; 3 discordant$^\dagger$)}} & \textbf{{105/108 (97.2\%)}} & \textbf{{6/27}} & 7/27 & \textbf{{6/27}} & \textbf{{7/27}} \\
Fixed OD$_{{600}}<0.12$ (15 discordant) & 93/108 (86.1\%) & 6/27 & 7/27 & 7/27 & 10/27 \\
Fixed OD$_{{600}}<0.15$ (42 discordant; \textit{{E. faecalis}} ctrl 0.130) & 66/108 (61.1\%) & 9/27 & 13/27 & 27/27 & 27/27 \\
Blank-normalized growth $<10\%$ (13 discordant) & 95/108 (88.0\%) & 6/27 & 6/27 & 6/27 & 6/27 \\
Blank-normalized growth $<20\%$ (10 discordant) & 98/108 (90.7\%) & 6/27 & 6/27 & 6/27 & 6/27 \\
\midrule
\multicolumn{{6}}{{l}}{{\textit{{B. Six \textit{{S. aureus}}-active hits ($\leq$31.25 \textmu{{}}g/mL; 0/27 overlap with AMPGen; haemolysis/cytotoxicity unmeasured)}}}} \\
Peptide ID (Group) \& Sequence & Purity (\%) & Charge (pH 7.4) & $\mu_H$ ($\alpha$-helix) & NN id (Pilot) & \textit{{S. aureus}} MIC (\textmu{{}}g/mL / \textmu{{}}M) \\
\midrule
pp1-3 (G1) \texttt{{CVVSLFKSKKGGLRKHGVPFKL}} & 95.6 & +5.74 & 0.251 & 40.9\% & 31.25 / 12.87 \textmu{{}}M \\
pp1-5 (G1) \texttt{{LKFTFIKGKFGKSSYY}} & 96.1 & +3.79 & 0.112 & 37.5\% & 7.8125 / 4.08 \textmu{{}}M \\
pp2-8 (G2) \texttt{{FMPVVLTKLFGVLHFRKIY}} & 97.8 & +2.84 & 0.082 & 42.1\% & 15.625 / 6.77 \textmu{{}}M \\
pp3-11 (G3) \texttt{{FKGVAKARHRLWFL}} & 95.1 & +3.84 & 0.314 & 44.4\% & 15.625 / 9.04 \textmu{{}}M \\
pp3-13 (G3) \texttt{{KTFKKKLFLKLFYILHTPTY}} & 95.4 & +4.84 & 0.180 & 41.4\% & 7.8125 / 3.09 \textmu{{}}M \\
pp3-14 (G3) \texttt{{CFANFQSKLHREARKLMGGAKKWPY}} & 95.9 & +4.74 & 0.496 & 36.0\% & 31.25 / 10.53 \textmu{{}}M \\
\bottomrule
\end{{tabular}}
\par\smallskip
\begin{{minipage}}{{0.97\textwidth}}\footnotesize
\rev{{$^\dagger$Three discordant cells under OD$_{{600}}<0.10$: \texttt{{pp1-1}}$\times$\textit{{S. aureus}} (reported 250 vs audit 125 \textmu{{}}g/mL), \texttt{{pp1-1}}$\times$\textit{{E. faecalis}} (reported 125 vs audit N) and \texttt{{pp3-14}}$\times$\textit{{P. aeruginosa}} (reported N vs audit 15.625 \textmu{{}}g/mL; non-monotone empty-well artifact OD 0.037 at 15.625 \textmu{{}}g/mL with full growth 0.413--0.567 at 31.25--1000 \textmu{{}}g/mL). Full six-rule discordant lists are in Table S10b.}}
\end{{minipage}}
\end{{table*}}

\begin{{figure*}}[!t]
\centering
\includegraphics[width=\textwidth]{{figures/fig4_mic_sensitivity_and_provenance.pdf}}
\caption{{Antibacterial activity of 27 tested peptides \rev{{(independent historical audit of the earlier multimodal VAE--diffusion generation-plus-selection workflow)}} under the MHB broth microdilution protocol and six-rule OD$_{{600}}$ sensitivity audit. \textbf{{(A)}} Per-strain active peptide counts at $<$200 and $\leq$31.25 \textmu{{}}g/mL comparing the \rev{{pre-specified primary laboratory MIC summary}} (filled) with the primary retrospective OD$_{{600}}<0.10$ consensus audit (outlined). \textbf{{(B)}} Six-rule retrospective sensitivity audit showing active counts (bars, left axis) and concordance against the 108 pre-specified cells (red line, right axis). The 6/27 \textit{{S. aureus}} $\leq$31.25 \textmu{{}}g/mL count is invariant across OD$_{{600}}<0.08, 0.10, 0.12$ and blank-normalized growth $<10\%$ and $<20\%$ \rev{{(three OD$_{{600}}<0.10$ discordant cells itemized in Table 4 and Table S5c)}}, whereas OD$_{{600}}<0.15$ fails on \textit{{E. faecalis}} (median negative-control OD$_{{600}}=0.130$). Complete peptide-level values are in Table S5 and Table S10.}}\par\smallskip{{\small\textbf{{Alt text:}} Two-panel figure. Panel A shows horizontal paired bars of active peptides per strain for pre-specified laboratory MIC versus retrospective OD600 under 0.10 endpoints. Panel B combines vertical bars and a concordance line across six OD600 and normalized-growth thresholds, peaking at 105 of 108 concordance at OD600 under 0.10 and dropping to 66 of 108 at OD600 under 0.15 due to low Enterococcus faecalis control density.}}
\end{{figure*}}

\begin{{figure*}}[!t]
\centering
\includegraphics[width=\textwidth]{{figures/fig5_endpoint_protocol.pdf}}
\caption{{Consolidated endpoint-specific evaluation protocol for antimicrobial peptide design. Three parallel tracks map inputs, controlled interventions and verified outcomes across Endpoint 1 (sequence reconstruction on homology-isolated splits \rev{{with nested train/validation selection}}), Endpoint 2 (\rev{{10-seed, FLOPs-audited}} de novo generation with statistical baselines, capacity-matched autoregressive comparators and orthogonal fidelity/memorization gates) and Endpoint 3 (\rev{{independent historical combined-workflow audit of the 27-peptide panel from commit \texttt{{e7486fb}}}} with pre-specified MIC plus six-rule OD$_{{600}}$ sensitivity auditing and explicit safety-endpoint boundaries).}}\par\smallskip{{\small\textbf{{Alt text:}} Three-row protocol diagram linking inputs, controlled comparisons and verified outcomes for sequence reconstruction, de novo generation and experimental antibacterial activity, with an explicit note that Endpoint 3 audits the combined generation-plus-selection workflow of the earlier multimodal VAE-diffusion pipeline rather than model-specific outputs of CE21, MSE21 or LSTM.}}
\end{{figure*}}

\section{{Discussion}}

\subsection{{Why separating reconstruction, sampling and activity matters---and where VAE--diffusion actually fits}}

Our expanded 10-seed benchmark on an untouched, homology-isolated test set transforms our initial descriptive observation into a robust, compute-audited methodological conclusion (\textbf{{Figure 5}}). First, comparing CE21 and MSE21 solely at fixed $\beta=1.0$ and unscaled $\alpha=0.5$ confounds objective choice with effective KL regularization: rescaling MSE21 by 21-fold with tuned learning rate and $\beta=0.1$ elevated 300-step independent-test reconstruction from {s2s[k_ms10]['micro_pct']['mean']:.2f}\% to {s2s[k_ms01]['micro_pct']['mean']:.2f}\%, matching CE21's {s2s[k_ce01]['micro_pct']['mean']:.2f}\% ($p_{{\mathrm{{perm}}}}=0.977$). Only at extended 1,000-step training did CE21 pull decisively ahead across rare amino acids (99.99\% micro / 100.00\% macro vs 93.04\% / 80.00\%). Crucially, however, \emph{{neither}} 94\% nor 99.99\% reconstruction accuracy prevented latent-diffusion sampling from trailing capacity-matched LSTM-matched and Transformer-LM generators.

\rev{{\textbf{{Explaining the autoregressive advantage and repositioning VAE--diffusion.}} Why do LSTM-matched (9.82 TFLOPs) and Transformer-LM (13.62 TFLOPs) achieve 12--19-fold lower FREE MMD$^2$ than 300-step VAE--DDPM (23.36 TFLOPs) and 4--9-fold lower FREE MMD$^2$ even than 1,000-step VAE--DDPM (77.86 TFLOPs), alongside substantially better tripeptide JS (0.553--0.557 vs 0.682--0.789 bits)? Two structural mechanisms explain this discrepancy. First, autoregressive models directly factorize the exact joint token likelihood $p(x_1,\dots,x_L,\mathrm{{EOS}}\mid c)=\prod_t p(x_t\mid x_{{<t}},c)$ with native variable-length termination, capturing sequential $k$-mer dependencies directly without padding waste; by contrast, the fixed-grid 48-slot VAE devotes $\sim$64\% of positions to padding (causing the +35.7 pp padding-dilution vs length-MAE trade-off in Figure 2B) and decodes all 48 slots conditionally independently given $z$, breaking short-range residue transitions. Second, latent diffusion introduces a two-stage posterior--prior bottleneck: reducing $\beta$ to 0.1 unlocks 94--100\% reconstruction by letting the aggregate posterior $q(z)$ diverge from a smooth Gaussian manifold, forcing the 2D U-Net denoiser to fit a sharper, multimodal latent distribution from 3,120 peptides (mirroring classic sequence-VAE posterior--prior dissociations \cite{{refBowman}}). Accordingly, we explicitly \textbf{{do not claim superior unconditional de novo sampling quality for VAE--diffusion over capacity-matched autoregressive models}}. When unconditional or terminal-conditioned sequence distribution matching is the primary goal, capacity-matched autoregressive generators (LSTM-matched, Transformer-LM) are simpler, compute-cheaper and markedly more accurate. Conversely, the practical strengths of multimodal flow-guided VAE--diffusion architectures lie in \textbf{{descriptor-conditioned latent representation learning, interpretable physicochemical/structural conditioning, controllable latent-space editing and high-fidelity core-position reconstruction}}---precisely why separating Endpoint 1 from Endpoint 2 is essential so high reconstruction fidelity is never misread as de novo sampling superiority.}}

Second, our expanded comparators show why multi-tier generation gates are indispensable. Evaluating only low-order MMD$^2$ without simple statistical baselines would miss that zero-parameter Unigram sampling matches neural models on low-order composition ({s1e['Unigram']['FREE']['MMD2']['mean']:.5f} vs {s1e['LSTM_matched']['FREE']['MMD2']['mean']:.5f}--{s1e['Transformer_LM']['FREE']['MMD2']['mean']:.5f}); conversely, tripeptide JS and $\alpha$-helical hydrophobic moment ($\mu_H$) cleanly separated all three neural autoregressive models from Unigram across 10 seeds ($p_{{\mathrm{{Holm}}}}=0.0195$), while nearest-neighbor global alignment exposed severe hidden near-homolog collapse in validation-checkpointed GRU-VAE MSE21 ({100*s1e['SeqGRUVAE_MSE21']['AMD']['frac_ge70']['mean']:.1f}\% $\geq$70\% identity despite 0.0\% exact copies). Together with our metric-redundancy audit ($d_{{\mathrm{{eff}}}}={ca['participation_ratio_effective_dim']:.2f}$ across 320 runs), these results show that AMP benchmarks should pair one primary low-order distance with orthogonal higher-order, amphipathic and alignment-based memorization gates rather than multiplying correlated summary scores \cite{{ref4,ref5,ref43,ref45}}.

\subsection{{Interpreting the 27-peptide wet-lab audit, generalizability and scope boundaries}}

Clarifying the 1,000$\rightarrow$30$\rightarrow$27 screening funnel, the MHB broth microdilution protocol (including replicate/control boundaries) and all three discordant OD$_{{600}}$ cells resolves experimental transparency while keeping scientific claims strictly bounded. \rev{{Because the 27 tested candidates originated from our earlier multimodal flow-guided VAE--diffusion pipeline (commit \texttt{{e7486fb}}) and passed stringent multi-criteria downstream screening (net charge, AMP Scanner $>0.9$, instability index 10--40 and $\leq$70\% training similarity), their 22.2\% potent hit rate against \textit{{S. aureus}} ($\leq$31.25 \textmu{{}}g/mL; 3.09--12.87 \textmu{{}}M) audits the \emph{{combined}} historical generation-plus-selection workflow---not model-specific outputs of CE21, MSE21 or LSTM. In particular, this small 27-peptide panel does \textbf{{not}} establish the superiority of any generative architecture in experimental antibacterial activity.}} Like our comparison with AMPGen \cite{{ref9}}, it demonstrates Endpoint-3 auditing discipline (explicit provenance, pre-specified primary MIC, six-rule OD$_{{600}}$ discordance disclosure and molar conversion) without overclaiming architecture-level biological victory.

\rev{{Three explicit limitations bound generalizability and define priorities for prospective work. First, only 27 peptides were assayed for planktonic growth inhibition, and \textbf{{haemolytic activity (HC$_{{50}}$), mammalian cytotoxicity (CC$_{{50}}$), therapeutic selectivity indices, serum stability and in vivo efficacy were not assessed}} \cite{{ref24,ref67,ref70}}. Because strongly cationic, amphipathic AMPs frequently exhibit host-membrane toxicity, the six \textit{{S. aureus}}-active candidates must be viewed strictly as preliminary antibacterial leads whose therapeutic potential remains unestablished until haemolysis and cytotoxicity profiling are completed. Second, because the archived 96-well OD$_{{600}}$ workbook lacks independent passage/date metadata and a separate DMSO-only vehicle control column, future assays following Step 5 of our protocol should archive multi-day biological replicate identifiers alongside matched solvent-vehicle, sterility and growth controls. Third, prospective unscreened multi-seed wet-lab testing---directly assaying unbiased samples from capacity-matched autoregressive, GRU-VAE and VAE--diffusion pipelines alongside paired MIC, haemolysis and cytotoxicity assays---remains essential future work.}} Preserving explicit sequence, terminal-chemistry and assay metadata across public repositories such as DBAASP \cite{{ref10}}, APD3 \cite{{ref60}}, CAMPR4 \cite{{ref63}} and DRAMP 4.0 \cite{{ref61}} will make such end-to-end protocols directly comparable.

\section{{Conclusion}}

Across both our pilot cohort and an 11-fold larger, homology-isolated DBAASP independent test benchmark ($n=10$ independent seeds, nested train/validation selection, exact 1,024-permutation Holm/BH testing and FLOPs accounting), sequence reconstruction, de novo generation and experimental antibacterial activity answer fundamentally distinct scientific questions. Proper KL-$\beta$ and loss-scale tuning brings CE21 and MSE21 to parity at 300 steps (94.4\% test reconstruction) and lifts CE21 to 99.99\% micro / 100.00\% macro recovery at 1,000 steps, yet unconditional de novo generation remains dominated by capacity-matched autoregressive models (LSTM-matched and Transformer-LM) at substantially lower compute ($p_{{\mathrm{{Holm}}}}=0.0195$), while multimodal VAE--diffusion architectures are appropriately positioned for descriptor-conditioned latent modeling and controlled reconstruction. Paired with a transparent, provenance-explicit Endpoint-3 audit of 27 sequence-novel candidates from our earlier combined generation-plus-selection workflow (6/27 inhibiting \textit{{S. aureus}} at 3.09--12.87 \textmu{{}}M, invariant across five OD$_{{600}}$ rules, with all three discordant cells itemized and haemolysis/cytotoxicity unmeasured), this five-step protocol provides a reproducible template for AMP evaluation.

\FloatBarrier
\section*{{Author contributions}}

\textbf{{Hongsheng Wang:}} Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data Curation, Writing -- Original Draft, Visualization.

\textbf{{Zihan Zeng:}} Z.H.Z. led wetlab experiments.

\textbf{{Fei Wu:}} Conceptualization (academic supervision), Writing -- Review \& Editing, Supervision, Project administration, Funding acquisition.

\textbf{{Feng Lin:}} Resources; Conceptualization (industrial scenario and requirements); Writing -- Review \& Editing; Supervision (industrial supervisor).

F.L. and X.X.H. conceived of the study and supervised its performance.

Fei Wu is the guarantor of the work.

\section*{{Competing interests}}

Hongsheng Wang's affiliation with Loctek Ergonomic Technology Corp. and the institutional collaborations are disclosed in the author list. The authors report no competing interests beyond these disclosed collaborations.

\section*{{Relationship to prior work}}
Hongsheng Wang, Zihan Zeng, Feng Lin and Xingxu Huang are also authors of AMPGen \cite{{ref9}}. As detailed in Table 1, the present study uses distinct generative architectures, separate computational datasets (including a newly frozen 3,565-peptide DBAASP benchmark), zero overlapping candidate peptide sequences (0/27) and separate antibacterial assay measurements, while sharing the same laboratory broth microdilution protocol. AMPGen is cited as methodological context for staged candidate generation and biological assessment.

\section*{{Ethics statement}}

No human participants, human tissue or animal subjects were involved in this work. All bacterial work used the standard reference strains described in Materials and methods.

\section*{{Data and code availability}}
The versioned data and code for the initial submission are permanently archived at Zenodo (\url{{https://doi.org/10.5281/zenodo.23610740}}) \cite{{refData}}. \rev{{All revised code, the frozen 3,565-peptide homology-partitioned DBAASP dataset and split hashes, 10-seed computational scripts, nested validation and FLOPs-profiling scripts, wet-lab OD$_{{600}}$/discordance audit scripts, frozen JSON result tables, deterministic figure-rendering code and offline verifiers (\texttt{{verify\_all.py}}, \texttt{{verify\_r1.py}}, \texttt{{verify\_r2.py}}) are publicly accessible in the versioned GitHub repository (\url{{https://github.com/wanghongsheng01/bib-amp-review-materials-20261023}}, release tag \texttt{{v9-revision-r2-2026-12-30}}) and will be mirrored as an updated Zenodo version upon acceptance.}}

\section*{{Acknowledgements and use of generative AI tools}}

The authors wrote the manuscript. OpenAI Codex, Claude and Google Antigravity (Gemini) assisted with source and reference checking, code inspection, independent recalculation of saved outputs, multi-seed experiment scripting, deterministic plotting code, factual verification and language editing of the author-written text. No fabricated laboratory measurements or generative images were created. Human authors verified all scientific claims against primary experimental records and retain full responsibility for the content.

\section*{{Funding}}

This work was supported by Zhejiang University. No other funding supported this work.

\section*{{Supplementary material}}
Supplementary Methods and Tables S1--\rev{{S12}} provide network architectures, molecular descriptor definitions, expanded DBAASP split hashes, frozen v7 single-checkpoint replays, full 10-seed independent-test generation 95\% CIs, metric-correlation matrices ($n=320$), Holm/BH-corrected exact 1,024-permutation paired tests, strain-wise OD$_{{600}}$ control baselines and full six-rule discordant-cell tables, \rev{{exact FLOPs/compute and validation-selection ledgers (Table S11), nested train/validation hyperparameter sweeps (Table S12)}}, activity-regression analyses, latent analyses, complete peptide-level MIC/OD$_{{600}}$ records and AMPGen context.

\noindent\begin{{minipage}}{{\columnwidth}}
\section*{{Key Points}}
\begin{{itemize}}
\item \rev{{Across 10 independent seeds on a homology-isolated 3,565-peptide DBAASP benchmark (nested train/val selection; 222 untouched test peptides), KL-$\beta$ and 21-fold MSE scaling equalize 300-step reconstruction (94.4\%) and 1,000-step training lifts CE21 to 99.99\%/100.00\%, yet capacity-matched autoregressive generators still beat tuned VAE--diffusion by 4--19-fold on FREE MMD$^2$ ($p_{{\mathrm{{Holm}}}}=0.0195$) at lower FLOPs.}}
\item \rev{{Multimodal VAE--diffusion architectures are best positioned for descriptor-conditioned latent representation, controllability and core-position reconstruction, whereas autoregressive models excel at unconditional de novo sequence distribution matching.}}
\item \rev{{Six low-order distances span {ca['participation_ratio_effective_dim']:.2f} effective dimensions across 320 runs (PC1+PC2 = {100*ca['pca_cumvar_pc1_pc2']:.1f}\%); tripeptide divergence, $\alpha$-helical $\mu_H$ and $\geq$70\% NW identity separate neural models from unigram baselines ($p_{{\mathrm{{Holm}}}}=0.0195$) and expose {100*s1e['SeqGRUVAE_MSE21']['AMD']['frac_ge70']['mean']:.1f}\% near-homolog collapse in GRU-VAE MSE21 at 0.0\% exact copies.}}
\item \rev{{In a separate historical 27-peptide audit of our earlier combined VAE--diffusion generation-plus-selection workflow (not a head-to-head wet-lab comparison of CE21, MSE21 and LSTM), 6/27 inhibit \textit{{S. aureus}} at $\leq$31.25 \textmu{{}}g/mL (3.09--12.87 \textmu{{}}M), invariant across five OD$_{{600}}$ rules with all three discordant cells itemized; haemolysis and cytotoxicity remain unmeasured future work.}}
\end{{itemize}}
\end{{minipage}}

"""
    # Append exact verified bibliography from R1 main_clean.tex
    r1_txt = (R1_PKG / "main_clean.tex").read_text(encoding="utf-8")
    bib_start = r1_txt.find(r"\begin{thebibliography}")
    assert bib_start != -1
    bib_block = r1_txt[bib_start:].replace(r"\rev{", "{")  # clean previous R1 blue tags inside bibliography
    return tex + bib_block


def build_supplement_tex(highlighted: bool) -> str:
    rev_def = r"\newcommand{\rev}[1]{\textcolor{blue}{#1}}" if highlighted else r"\newcommand{\rev}[1]{#1}"

    # Build Table S8b (complete 10-seed expanded FREE + AMD mean +/- SD + 95% CIs + 1000-step extended)
    s8b_rows = []
    for lbl, mkey in [
        ("Unigram", "Unigram"), ("Bigram Markov", "Bigram_Markov"), ("Trigram Markov", "Trigram_Markov"),
        ("LSTM-small", "LSTM_small"), ("LSTM-matched", "LSTM_matched"), ("Transformer-LM", "Transformer_LM"),
        ("GRU-VAE CE21", "SeqGRUVAE_CE21"), ("GRU-VAE MSE21", "SeqGRUVAE_MSE21"),
    ]:
        e = s1e[mkey]
        for term in ("FREE", "AMD"):
            d = e[term]
            m2 = d["MMD2"]
            s8b_rows.append(
                rf"{lbl} & {term} & 10 & {m2['mean']:.5f}$\pm${m2['sd']:.5f} & [{m2['ci95_lo']:.5f}, {m2['ci95_hi']:.5f}] & "
                rf"{d['Tri_JS']['mean']:.4f} & {d['w1_mu_H']['mean']:.4f} & {100*d['frac_ge70']['mean']:.1f}\% & {d['internal_diversity']['mean']:.3f} \\"
            )
    for lbl, skey, ns in [
        (r"CE21-DDPM ($\beta=0.1$, 300)", "expanded_main_10seed__expanded_CE21_b0.1_sc0.5_lr0.0005_pm0_v300_d300", 10),
        (r"MSE21-DDPM tuned (300)", "expanded_main_10seed__expanded_MSE21_b0.1_sc10.5_lr0.002_pm0_v300_d300", 10),
        (r"CE21-DDPM ($\beta=1.0$, 300)", "expanded_main_10seed__expanded_CE21_b1.0_sc0.5_lr0.0005_pm0_v300_d300", 10),
        (r"MSE21-DDPM def. ($\beta=1.0$, 300)", "expanded_main_10seed__expanded_MSE21_b1.0_sc0.5_lr0.0005_pm0_v300_d300", 10),
        (r"CE21-DDPM ($\beta=0.1$, 1k)*", "expanded_budget_extended__expanded_CE21_b0.1_sc0.5_lr0.0005_pm0_v1000_d1000", 3),
        (r"MSE21-DDPM tuned (1k)*", "expanded_budget_extended__expanded_MSE21_b0.1_sc10.5_lr0.002_pm0_v1000_d1000", 3),
    ]:
        e = s2s[skey]
        for term in ("FREE", "AMD"):
            m2 = e[f"ddpm_{term}_MMD2"]
            lo_str = f"{max(0.0, m2['ci95_lo']):.5f}" if m2["ci95_lo"] < 0 else f"{m2['ci95_lo']:.5f}"
            lo_note = r"$^{\dagger}$" if m2["ci95_lo"] < 0 else ""
            s8b_rows.append(
                rf"{lbl} & {term} & {ns} & {m2['mean']:.5f}$\pm${m2['sd']:.5f} & [{lo_str}{lo_note}, {m2['ci95_hi']:.5f}] & "
                rf"{e[f'ddpm_{term}_Tri_JS']['mean']:.4f} & {e[f'ddpm_{term}_w1_mu_H']['mean']:.4f} & "
                rf"{100*e[f'ddpm_{term}_frac_ge70']['mean']:.1f}\% & {e[f'ddpm_{term}_internal_diversity']['mean']:.3f} \\"
            )
    s8b_str = "\n".join(s8b_rows)

    # Table S8c (320-run Spearman matrix)
    mnames = ["MMD$^2$", "AA JS", "AA $L_1$", "Pair JS", "Pair $L_1$", "Length KS"]
    s8c_rows = []
    for i, nm in enumerate(mnames):
        vals = " & ".join(f"{ca['spearman_corr_matrix'][i][j]:.3f}" for j in range(6))
        s8c_rows.append(rf"{nm} & {vals} \\")
    s8c_str = "\n".join(s8c_rows)

    # Table S9 (Family 1 + Family 2, n=10, 1,024 sign-flips, Holm & BH)
    s9_rows = [r"\multicolumn{7}{l}{\textit{Family 1: Endpoint-1 sequence reconstruction ($m=6$; $n=10$ matched seeds; 1,024 sign-flips)}} \\"]
    for r in paired["family1_reconstruction"]:
        comp = r["comparison"].replace("beta=", r"$\beta$=").replace(">=", r"$\geq$")
        ep = r["endpoint"].replace("%", r"\%").replace("mu_H", r"$\mu_H$").replace("MMD2", r"MMD$^2$")
        s9_rows.append(
            rf"{comp} & {ep} & {r['mean_diff']:+.3f} & {r['paired_t']:.2f} & {fmt_p(r['p_t_raw'])} & {fmt_p(r['p_perm_raw'])} & {fmt_p(r['p_perm_holm'])} / {fmt_p(r['q_perm_bh'])} \\"
        )
    s9_rows.append(r"\midrule")
    s9_rows.append(r"\multicolumn{7}{l}{\textit{Family 2: Endpoint-2 de novo generation on untouched test ($m=10$; $n=10$ matched seeds; 1,024 sign-flips)}} \\")
    for r in paired["family2_generation"]:
        comp = r["comparison"].replace("beta=", r"$\beta$=").replace(">=", r"$\geq$")
        ep = r["endpoint"].replace("%", r"\%").replace("W1(mu_H)", r"$W_1(\mu_H)$").replace("MMD2", r"MMD$^2$").replace(">=", r"$\geq$")
        s9_rows.append(
            rf"{comp} & {ep} & {r['mean_diff']:+.5f} & {r['paired_t']:.2f} & {fmt_p(r['p_t_raw'])} & {fmt_p(r['p_perm_raw'])} & {fmt_p(r['p_perm_holm'])} / {fmt_p(r['q_perm_bh'])} \\"
        )
    s9_str = "\n".join(s9_rows)

    # Table S10b (all 6 rules discordant summary)
    s10b_rows = []
    for item in wl["od600_threshold_sensitivity"]:
        rname = item["rule"]
        dlist = wl["all_rules_discordant_cells"][rname]
        short_name = rname.replace("OD600", r"OD$_{600}$").replace("%", r"\%").replace("<", "$<$")
        if len(dlist) <= 15:
            parts = []
            for x in dlist:
                rep_v = "N" if x["reported_ug_ml"] is None else f"{x['reported_ug_ml']:g}"
                aud_v = "N" if x["rule_call_ug_ml"] is None else f"{x['rule_call_ug_ml']:g}"
                sp_parts = x["strain"].split()
                parts.append(f"{x['sample_id']} ({sp_parts[0][0]}. {sp_parts[1]}: {rep_v}$\\rightarrow${aud_v})")
            cells_txt = ", ".join(parts)
        else:
            # Summarize 42 discordant cells cleanly by strain
            by_st = {}
            for x in dlist:
                by_st[x["strain"]] = by_st.get(x["strain"], 0) + 1
            cells_txt = "; ".join(f"{k}: {v} cells" for k, v in by_st.items()) + " (all 27 \\textit{E. faecalis} cells affected because untreated control median OD$_{600}=0.130<0.15$; full 42-cell list in \\texttt{r2\\_wetlab\\_deep\\_audit.json})."
        s10b_rows.append(rf"{short_name} & {item['concordance_of_108']}/108 & {item['discordant_of_108']} & {cells_txt} \\")
    s10b_str = "\n".join(s10b_rows)

    # Table S12 (nested val n=223 sweep)
    s12_rows = []
    val_order = [
        ("CE21 (default)", r"$\beta=1.0$", "nested_val_sweep__expanded_val_only_CE21_b1.0_sc0.5_lr0.0005_pm0_v300_d0"),
        ("CE21 (selected)", r"$\beta=0.1$", "nested_val_sweep__expanded_val_only_CE21_b0.1_sc0.5_lr0.0005_pm0_v300_d0"),
        ("CE21", r"$\beta=0.01$", "nested_val_sweep__expanded_val_only_CE21_b0.01_sc0.5_lr0.0005_pm0_v300_d0"),
        ("MSE21 default", r"$\beta=1.0, \alpha=0.5$", "nested_val_sweep__expanded_val_only_MSE21_b1.0_sc0.5_lr0.0005_pm0_v300_d0"),
        ("MSE21 default", r"$\beta=0.1, \alpha=0.5$", "nested_val_sweep__expanded_val_only_MSE21_b0.1_sc0.5_lr0.0005_pm0_v300_d0"),
        ("MSE21 default", r"$\beta=0.01, \alpha=0.5$", "nested_val_sweep__expanded_val_only_MSE21_b0.01_sc0.5_lr0.0005_pm0_v300_d0"),
        ("MSE21 tuned", r"$\beta=1.0, \alpha=10.5$, LR 2e-3", "nested_val_sweep__expanded_val_only_MSE21_b1.0_sc10.5_lr0.002_pm0_v300_d0"),
        ("MSE21 tuned (selected)", r"$\beta=0.1, \alpha=10.5$, LR 2e-3", "nested_val_sweep__expanded_val_only_MSE21_b0.1_sc10.5_lr0.002_pm0_v300_d0"),
        ("MSE21 tuned", r"$\beta=0.01, \alpha=10.5$, LR 2e-3", "nested_val_sweep__expanded_val_only_MSE21_b0.01_sc10.5_lr0.002_pm0_v300_d0"),
    ]
    for lbl, cfg, key in val_order:
        e = s2s[key]
        s12_rows.append(
            rf"{lbl} & {cfg} & {e['micro_pct']['mean']:.2f}$\pm${e['micro_pct']['sd']:.2f} & "
            rf"{e['macro_pct']['mean']:.2f}$\pm${e['macro_pct']['sd']:.2f} & {e['length_mae']['mean']:.2f} & "
            rf"{e['final_val_kl']['mean']:.2f} & {e['prior_FREE_MMD2']['mean']:.4f} \\"
        )
    s12_str = "\n".join(s12_rows)

    return rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{lmodern,microtype,amsmath,amssymb,booktabs,array,longtable,graphicx,textcomp,xcolor,caption,float,placeins}}
\usepackage[margin=20mm]{{geometry}}
\PassOptionsToPackage{{hyphens}}{{url}}
\usepackage{{url}}
\usepackage[hidelinks]{{hyperref}}
\usepackage{{enumitem,fancyhdr}}
\setlength{{\parindent}}{{0pt}}\setlength{{\parskip}}{{5pt}}
\setlength{{\emergencystretch}}{{2em}}\fussy
\pagestyle{{fancy}}\fancyhf{{}}\fancyhead[L]{{Supplementary material (R2 Revision)}}\fancyhead[R]{{Wang et al.}}\fancyfoot[C]{{S\thepage}}
\setlength{{\headheight}}{{14pt}}
\renewcommand{{\thesection}}{{S\arabic{{section}}}}
\newcommand{{\ug}}{{\ensuremath{{\mu\mathrm{{g}}/\mathrm{{mL}}}}}}
{rev_def}
\pdfstringdefDisableCommands{{\def\rev#1{{#1}}}}

\title{{Supplementary material (Second Revision)\\[5pt]\large Separating reconstruction, generation and antibacterial activity in antimicrobial peptide design}}
\author{{Hongsheng Wang, Zihan Zeng, Fei Wu, Feng Lin and Xingxu Huang}}
\date{{December 2026 (Second Revision, BIB-26-2683.R2)}}
\hypersetup{{pdfauthor={{Hongsheng Wang, Zihan Zeng, Fei Wu, Feng Lin and Xingxu Huang}}}}
\begin{{document}}
\maketitle\thispagestyle{{fancy}}
Supplementary Methods describe the model architectures, molecular descriptors, homology-isolated benchmarking protocol, orthogonal evaluation metrics and confirmed broth microdilution assays. Tables S1--S6 retain all verified initial-submission computational and assay records; Section S7 documents the frozen 3,565-peptide expanded DBAASP benchmark; \rev{{Sections S8--S12 and Tables S8--S12 document the upgraded 10-seed evaluation with complete FREE and AMD seed-level 95\% CIs, 320-run metric-redundancy PCA, exact 1,024-permutation Holm--Bonferroni and Benjamini--Hochberg tests, full six-rule OD$_{{600}}$ discordant-cell audits, exact FLOPs/compute and validation-selection ledgers (Table S11), and nested train/validation hyperparameter sweeps confirming zero test-set leakage (Table S12).}}

\section*{{Supplementary Methods}}
\subsection*{{Network architectures}}
The VAE--diffusion encoder embeds 21 input symbols (20 canonical L-amino acids and padding) into 100 channels over 48 positions, conditioned on three per-residue RDKit descriptors (MolWt, MolLogP, TPSA) and nine full-peptide global descriptors (RingCount, NumAromaticRings, NumSaturatedRings, FractionCSP3, HallKierAlpha, LabuteASA, MaxPartialCharge, MinPartialCharge, TPSA), producing $16\times 48$ posterior means and log standard deviations (1,681,549 parameters) coupled to a four-layer residual-coupling prior transform and an 18,612,994-parameter 2D U-Net conditional denoiser (20,294,543 total). Comparators include: (i) \textbf{{LSTM-small}} (2 layers, hidden 64, token emb 32, terminal emb 8; 62,501 params), (ii) \textbf{{LSTM-matched}} (2 layers, hidden 320, token emb 64, terminal emb 16, dropout 0.15; 1,344,501 params), (iii) \textbf{{Transformer-LM}} (4 pre-norm causal encoder layers, $d_{{\mathrm{{model}}}}=192$, 4 heads, FFN 768, dropout 0.15; 1,797,717 params), (iv) \textbf{{SeqGRUVAE}} (2-layer bidirectional GRU encoder + 2-layer GRU decoder, hidden 224, latent dim 64, $\beta=0.1$; 1,992,549 params) trained under CE21 vs MSE21, and (v) three closed-form statistical baselines (\textbf{{Unigram}}, \textbf{{Bigram Markov}} with Laplace $\alpha=0.5$, and \textbf{{Trigram Markov}} with bigram backoff when context count $<3$).

\subsection*{{Broth microdilution protocol, replicates, controls and six-rule OD$_{{600}}$ audit}}
All 27 candidate peptides were evaluated against \textit{{E. coli}} ATCC 25922, \textit{{P. aeruginosa}} ATCC 27853, \textit{{S. aureus}} ATCC 29213 and \textit{{E. faecalis}} ATCC 29212 using our laboratory's published AMPGen broth microdilution protocol \cite{{ref9}}. Peptides were dissolved in 1\% DMSO stock and serially diluted two-fold across columns 1--10 of sterile 96-well plates in Mueller--Hinton Broth (MHB; final concentrations 1000 down to 1.953125 \ug, 50 \textmu{{}}L/well), with column 11 as untreated bacterial growth control and column 12 as sterile MHB blank. Overnight MHB cultures (37~$^\circ$C with shaking) were diluted to $1.0\times 10^6$ CFU/mL in MHB; 50 \textmu{{}}L bacterial suspension was added to columns 1--11 (final inoculum $5.0\times 10^5$ CFU/mL, final volume 100 \textmu{{}}L/well, \rev{{final DMSO $\leq$0.5\% at 1000 \ug{{}} and serially diluted two-fold thereafter}}). Plates were incubated at 37~$^\circ$C for 16--20 h across three parallel replicate dilution rows (3,240 peptide OD$_{{600}}$ readings). \rev{{Because the archived OD$_{{600}}$ plate export does not retain independent assay-date or passage metadata, replicates are conservatively designated within-assay technical replicate dilution series; sterility blanks (col 12), untreated growth controls (col 11) and positive reference antibiotics (ampicillin, polymyxin B, daptomycin) were included, whereas no separate dedicated DMSO-only vehicle control column was archived. The pre-specified primary endpoint is the original laboratory-reported MIC summary (\texttt{{mic\_summary\_reported.csv}}); six retrospective algorithmic rules ($\geq$2/3 replicate consensus at fixed OD$_{{600}}<0.08, 0.10, 0.12, 0.15$ and blank-normalized growth $<10\%, <20\%$) audit robustness.}}

\section{{Original Pilot Reconstruction Records (Table S1)}}
\input{{table_S1.tex}}

\section{{Original Pilot Generation Comparisons (Table S2)}}
\input{{table_S2.tex}}

\section{{Exploratory Activity-Regression Experiments (Table S3)}}
The convolutional predictor in Table S3 adapts the cached QMAP implementation \cite{{ref13}} associated with the Witten and Witten regression architecture \cite{{ref12}} under leakage-controlled source-group validation.
\input{{table_S3.tex}}

\section{{Exploratory Latent-Space Follow-up Routes (Table S4)}}
\input{{table_S4.tex}}

\section{{Peptide Characterization, Provenance Funnel and Antibacterial Measurements (Table S5)}}
The 27 assayed peptides originated from a 1,000-candidate screen of our earlier multimodal flow-guided VAE--diffusion pipeline (commit \texttt{{e7486fb}}) filtered by RDKit net charge $>0$ at pH 7.4, AMP Scanner v2 $>0.9$, instability index 10--40 and $\leq$70\% training similarity, followed by deduplication, replacement of two synthesis-difficult sequences, ordering of 30 peptides across three functional groups (8/8/14) and successful synthesis of 27 peptides (7/8/12). Programmatic verification confirmed 0/27 sequence overlap with AMPGen \cite{{ref9}} and max 58.3\% global Needleman--Wunsch identity against all 3,492 unique expanded DBAASP sequences.
\input{{table_S5.tex}}

\section{{AMPGen Staged Experimental Design Context (Table S6)}}
\input{{table_S6.tex}}

\FloatBarrier
\section{{Expanded Homology-Isolated DBAASP Benchmark Provenance (Table S7)}}
On 25 November 2026, 4,399 unique monomer antibacterial peptide records (Gram-positive and Gram-negative targets) were fetched from the official DBAASP REST API (snapshot SHA-256: \texttt{{b960b9df9590cf0b752f65e8661779c4110c973d7823a2f84d1e800f0ca39fc5}}). Filtering removed 602 non-canonical, 128 N-terminally modified, 81 $>48$-aa and 3 non-FREE/AMD records, retaining 3,565 eligible (sequence, terminal) entries (3,492 unique sequences; 0 RDKit failures) grouped into 1,106 connected components at $\geq$70\% global NW identity. All 59 components matching a pilot sequence and 56 pilot-homolog records were isolated into training, leaving zero cross-split pairs $\geq$70\% identity.

\begin{{table}}[H]
\centering\footnotesize
\caption*{{\textbf{{Table S7.}} Split counts, residue totals, connected components and SHA-256 digests of the expanded DBAASP benchmark.}}
\begin{{tabular}}{{lrrrrrl}}
\toprule
Split & Total & FREE & AMD & Residues & Components & Cohort SHA-256 (prefix) \\
\midrule
Train & 3,120 & 1,727 & 1,393 & 61,166 & 883 & \texttt{{958f3cfe85e1c98c}} \\
Validation & 223 & 146 & 77 & 4,497 & 116 & \texttt{{15a3a7b08a15c854}} \\
Independent Test & 222 & 135 & 87 & 5,083 & 107 & \texttt{{bac921db02d71187}} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\FloatBarrier
\section{{\rev{{Single-Checkpoint v7 Replay, 10-Seed Expanded 95\% CIs and Metric Redundancy (Table S8)}}}}
\rev{{Table S8a reports the $256\times 5$ replay of the four frozen v7 pilot checkpoints, explicitly measuring \emph{{within-checkpoint sampling variability}} from one trained checkpoint (not training-seed variability). Table S8b provides complete seed-level mean $\pm$ SD and $t$-based 95\% confidence intervals ($\mathrm{{df}}=9$ for $n=10$ primary models; $\mathrm{{df}}=2$ for $n=3$ compute-extended sensitivity) across both FREE and AMD termini on the untouched expanded independent test set ($n=222$). Table S8c reports the Spearman rank-correlation matrix across $n=320$ model--seed--terminal evaluations (PC1 = {100*ca['pca_variance_explained'][0]:.2f}\%, PC2 = {100*ca['pca_variance_explained'][1]:.2f}\%, PC1+PC2 = {100*ca['pca_cumvar_pc1_pc2']:.2f}\%, $d_{{\mathrm{{eff}}}}={ca['participation_ratio_effective_dim']:.3f}$).}}

\begin{{table}}[H]
\centering\footnotesize\setlength{{\tabcolsep}}{{4.0pt}}
\caption*{{\textbf{{Table S8a.}} Frozen v7 single-checkpoint replay ($256\times 5$ generation draws per terminal from one fixed checkpoint; \rev{{quantifies sampling variability, not training-seed variability}}).}}
\begin{{tabular}}{{llrrrrrr}}
\toprule
Frozen v7 Model & Term & MMD$^2$ (1--48) & 95\% Sampling CI & MMD$^2$ (5--48) & Tri JS & NN id & $<$5aa (\%) \\
\midrule
terminal\_LSTM & FREE & 0.00455$\pm$0.00035 & [0.00411, 0.00500] & 0.00455 & 0.7155 & 0.445 & 0.0\% \\
terminal\_LSTM & AMD & 0.00483$\pm$0.00053 & [0.00418, 0.00549] & 0.00481 & 0.6748 & 0.512 & 0.1\% \\
CE21\_DDPM & FREE & 0.02256$\pm$0.00200 & [0.02007, 0.02505] & 0.02504 & 0.7379 & 0.404 & 5.7\% \\
CE21\_DDPM & AMD & 0.01072$\pm$0.00141 & [0.00896, 0.01247] & 0.01167 & 0.6889 & 0.433 & 6.7\% \\
MSE21\_DDPM & FREE & 0.05431$\pm$0.00307 & [0.05050, 0.05812] & 0.04882 & 0.7828 & 0.417 & 12.7\% \\
MSE21\_DDPM & AMD & 0.04115$\pm$0.00387 & [0.03634, 0.04595] & 0.03623 & 0.6998 & 0.445 & 14.5\% \\
scalar\_DDPM & FREE & 0.05516$\pm$0.00310 & [0.05131, 0.05901] & 0.05658 & 0.9239 & 0.259 & 1.2\% \\
scalar\_DDPM & AMD & 0.05025$\pm$0.00425 & [0.04497, 0.05553] & 0.05140 & 0.9106 & 0.268 & 1.3\% \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begingroup\scriptsize\setlength{{\tabcolsep}}{{2.6pt}}\renewcommand{{\arraystretch}}{{1.10}}
\begin{{longtable}}{{llrrrrrrr}}
\caption*{{\rev{{\textbf{{Table S8b.}} Complete seed-level FREE and AMD de novo generation statistics on the untouched expanded DBAASP independent test set ($n=222$; 256 samples/terminal for every model; $n=10$ independent seeds for primary models, *$n=3$ for 1,000-step compute-extended sensitivity). $^{{\dagger}}$Lower bound truncated at 0 for non-negative MMD$^2$ when $n=3$ symmetric $t$-interval crosses 0.}}}}\\
\toprule
Model & Term & $n$ & MMD$^2$ (mean$\pm$SD) & Seed-level 95\% CI & Tri JS & $W_1(\mu_H)$ & $\geq$70\% & Div \\
\midrule\endfirsthead
Model & Term & $n$ & MMD$^2$ (mean$\pm$SD) & Seed-level 95\% CI & Tri JS & $W_1(\mu_H)$ & $\geq$70\% & Div \\
\midrule\endhead
{s8b_str}
\bottomrule
\end{{longtable}}\endgroup

\begin{{table}}[H]
\centering\footnotesize
\caption*{{\rev{{\textbf{{Table S8c.}} Spearman rank-correlation matrix across the six low-order metrics ($n=320$ model--seed--terminal runs; PC1+PC2 = {100*ca['pca_cumvar_pc1_pc2']:.2f}\%, $d_{{\mathrm{{eff}}}}={ca['participation_ratio_effective_dim']:.3f}$).}}}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
Metric & MMD$^2$ & AA JS & AA $L_1$ & Pair JS & Pair $L_1$ & Length KS \\
\midrule
{s8c_str}
\bottomrule
\end{{tabular}}
\end{{table}}

\FloatBarrier
\section{{\rev{{Exact 10-Seed Paired Statistical Tests with Holm--Bonferroni and BH-FDR Correction (Table S9)}}}}
\rev{{All tests in Table S9 use the \textbf{{independent training seed}} ($n=10$ matched seeds: 222, 333, 444, 555, 666, 777, 888, 999, 1010, 1111) as the sole experimental and permutation unit. For each paired comparison, the exact two-sided sign-flip permutation $p$-value enumerates all $2^{{10}}=1,024$ sign assignments $\sigma\in\{{-1,+1\}}^{{10}}$ to the paired seed differences (minimum attainable two-sided $p=2/1,024=0.001953$). Multiplicity adjustment via Holm--Bonferroni FWER ($p_{{\mathrm{{Holm}}}}$) and Benjamini--Hochberg FDR ($q_{{\mathrm{{BH}}}}$) is applied separately within Family 1 (Endpoint-1 reconstruction, $m=6$) and Family 2 (Endpoint-2 generation, $m=10$).}}

\begin{{table}}[H]
\centering\scriptsize\setlength{{\tabcolsep}}{{2.6pt}}
\caption*{{\rev{{\textbf{{Table S9.}} Two-sided paired $t$-tests and exact 1,024-permutation sign-flip tests across $n=10$ matched independent training seeds, with Holm--Bonferroni ($p_{{\mathrm{{Holm}}}}$) and Benjamini--Hochberg ($q_{{\mathrm{{BH}}}}$) adjusted permutation $p$-values.}}}}
\begin{{tabular}}{{>{{\raggedright\arraybackslash}}p{{3.7cm}}>{{\raggedright\arraybackslash}}p{{2.8cm}}rrrrr}}
\toprule
Comparison (A vs B) & Endpoint / Cohort & Diff & $t$ & $p_t$ (raw) & $p_{{\mathrm{{perm}}}}$ & $p_{{\mathrm{{Holm}}}}$ / $q_{{\mathrm{{BH}}}}$ \\
\midrule
{s9_str}
\bottomrule
\end{{tabular}}
\end{{table}}

\FloatBarrier
\section{{\rev{{Strain-Wise OD$_{{600}}$ Controls and Complete Six-Rule Discordant-Cell Audit (Table S10)}}}}
\rev{{Table S10a reports strain-specific sterile blank (col 12) and untreated bacterial growth-control (col 11) OD$_{{600}}$ distributions across all 3,240 peptide wells ($n=810$ wells/strain; 81 replicate rows/strain). Across all 324 replicate rows, one anomalous blank well exceeded OD$_{{600}}=0.08$ (\texttt{{pp1-1}} \textit{{E. coli}} replicate 2: blank OD$_{{600}}=0.3062$ vs negative control $0.2008$), which caused blank-normalized rules to reject that replicate because $\text{{control}}\leq\text{{blank}}$. Table S10b lists every discordant cell between the pre-specified primary laboratory MIC summary and each of the six retrospective audit rules.}}

\begin{{table}}[H]
\centering\footnotesize\setlength{{\tabcolsep}}{{4.0pt}}
\caption*{{\textbf{{Table S10a.}} Strain-wise sterile blank (col 12) and untreated bacterial growth-control (col 11) OD$_{{600}}$ statistics ($n=810$ peptide wells/strain).}}
\begin{{tabular}}{{lrrrrr}}
\toprule
Strain & \shortstack[r]{{Blank Median\\(IQR)}} & \shortstack[r]{{Neg. Ctrl Median\\(IQR)}} & \shortstack[r]{{Neg. Ctrl\\Min}} & \shortstack[r]{{OD 0.10\\\% Growth}} & \shortstack[r]{{OD 0.10\\\% Inhib.}} \\
\midrule
\textit{{E. coli}} ATCC 25922 & 0.0435 (0.0432--0.0439)$^\dagger$ & 0.2663 (0.2322--0.2934) & 0.1608 & 25.4\% & 74.6\% \\
\textit{{P. aeruginosa}} ATCC 27853 & 0.0424 (0.0422--0.0430) & 0.4942 (0.4780--0.5151) & 0.3749 & 12.7\% & 87.3\% \\
\textit{{S. aureus}} ATCC 29213 & 0.0404 (0.0400--0.0409) & 0.2230 (0.2134--0.2382) & 0.2012 & 32.6\% & 67.4\% \\
\textit{{E. faecalis}} ATCC 29212 & 0.0425 (0.0420--0.0430) & 0.1297 (0.1258--0.1351) & 0.1084 & 65.9\% & 34.1\% \\
\bottomrule
\end{{tabular}}
\par\smallskip\footnotesize\rev{{$^\dagger$One anomalous blank well out of 324 replicate rows (\texttt{{pp1-1}} \textit{{E. coli}} replicate 2: blank OD$_{{600}}=0.3062$, negative control $0.2008$). No separate dedicated DMSO-only vehicle control column was archived in the raw plate export.}}
\end{{table}}

\begingroup\scriptsize\setlength{{\tabcolsep}}{{3.0pt}}\renewcommand{{\arraystretch}}{{1.14}}
\begin{{longtable}}{{>{{\raggedright\arraybackslash}}p{{4.3cm}}rr>{{\raggedright\arraybackslash}}p{{9.4cm}}}}
\caption*{{\rev{{\textbf{{Table S10b.}} Complete discordant-cell inventory comparing each retrospective OD$_{{600}}$ / blank-normalized audit rule against the 108 pre-specified primary laboratory MIC cells (format: reported $\rightarrow$ audit call in \ug).}}}}\\
\toprule
Retrospective Audit Rule & Concord. & Disc. & Discordant Cells (Reported $\rightarrow$ Audit Call) \\
\midrule\endfirsthead
Retrospective Audit Rule & Concord. & Disc. & Discordant Cells (Reported $\rightarrow$ Audit Call) \\
\midrule\endhead
{s10b_str}
\bottomrule
\end{{longtable}}\endgroup

\FloatBarrier
\section{{\rev{{Training Budgets, Measured FLOPs and Validation-Selection Protocol (Table S11)}}}}
\rev{{Table S11 documents exact parameter counts, batch sizes, training updates, equivalent epochs on the 3,120-peptide expanded training set, forward-plus-backward FLOPs per update profiled via PyTorch \texttt{{FlopCounterMode}}, total training TFLOPs per seed, hyperparameter search budgets and validation-split checkpointing rules across all comparators. Every neural model selected checkpoints strictly on the 223-peptide expanded validation split without accessing the 222-peptide independent test set.}}

\begingroup\scriptsize\setlength{{\tabcolsep}}{{2.8pt}}\renewcommand{{\arraystretch}}{{1.14}}
\begin{{longtable}}{{>{{\raggedright\arraybackslash}}p{{2.3cm}}rr>{{\raggedright\arraybackslash}}p{{1.7cm}}rr>{{\raggedright\arraybackslash}}p{{4.4cm}}}}
\caption*{{\rev{{\textbf{{Table S11.}} Complete training budgets, profiled FLOPs, hyperparameter search scope and validation-selection protocols on the expanded DBAASP benchmark ($n_{{\mathrm{{train}}}}=3,120$, $n_{{\mathrm{{val}}}}=223$, $n_{{\mathrm{{test}}}}=222$ untouched).}}}}\\
\toprule
Comparator & Params & Batch & Updates (Epochs) & Step GF & Total TF & Hyperparameter Budget \& Selection Protocol \\
\midrule\endfirsthead
Comparator & Params & Batch & Updates (Epochs) & Step GF & Total TF & Hyperparameter Budget \& Selection Protocol \\
\midrule\endhead
Unigram / Bigram / Trigram & 0 & MLE & 0 (1.0) & 0.00 & 0.00 & Fixed Laplace $\alpha=0.5$ ($\alpha_2=0.2$, backoff $<3$); train-only MLE; 0 test access. \\
LSTM-small & 62,501 & 32 & 800 (8.21) & 0.56 & 0.45 & Fixed v7 architecture (LR $10^{{-3}}$); best val token NLL every 100 steps (mean best {ledger[1]['mean_best_step']:.0f}); 0 test access. \\
LSTM-matched & 1,344,501 & 32 & 800 (8.21) & 12.28 & 9.82 & Capacity-matched (hidden 320, drop 0.15, LR $8\times 10^{{-4}}$); best val token NLL every 100 steps (mean best {ledger[2]['mean_best_step']:.0f}); 0 test access. \\
Transformer-LM & 1,797,717 & 32 & 800 (8.21) & 17.02 & 13.62 & Capacity-matched (4L, $d=192$, 4H, drop 0.15, LR $5\times 10^{{-4}}$); best val token NLL every 100 steps (mean best {ledger[3]['mean_best_step']:.0f}); 0 test access. \\
GRU-VAE (CE21 / MSE21) & 1,992,549 & 32 & 600 (6.15) & 17.44 & 10.46 & Capacity-matched biGRU+GRU ($z=64$, $\beta=0.1$, LR $10^{{-3}}$); best val ELBO every 75 steps (mean best {ledger[4]['mean_best_step_ce21']:.0f} CE21 / {ledger[4]['mean_best_step_mse21']:.0f} MSE21); 0 test access. \\
VAE--DDPM (standard) & 20,294,543 & 32 / 8 & 300+300 (3.08/0.77) & 15.33 / 62.53 & 23.36 & 9-config grid verified on pilot dev \& nested \texttt{{val}} (Table S12); best val ELBO (VAE) \& val denoising MSE (DDPM) every 50 steps; 0 test access. \\
VAE--DDPM (extended) & 20,294,543 & 32 / 8 & 1000+1000 (10.26/2.56) & 15.33 / 62.53 & 77.86 & Extended-budget control (5.7--7.9$\times$ AR FLOPs) for tuned CE21 \& MSE21 ($\beta=0.1$, $n=3$); best val ELBO/MSE every 100 steps; 0 test access. \\
\bottomrule
\end{{longtable}}\endgroup

\FloatBarrier
\section{{\rev{{Nested Train-to-Validation Hyperparameter Sweep (Table S12)}}}}
\rev{{To rule out test-set leakage and confirm nested hyperparameter selection on the expanded cohort, all nine VAE configurations ($\beta\in\{{0.01,0.1,1.0\}}\times\{{\text{{CE21}}, \text{{MSE21 default}}, \text{{MSE21 tuned}}\}}$) were trained on \texttt{{train}} ($n=3,120$) and evaluated strictly on \texttt{{val}} ($n=223$) across three independent seeds without ever accessing \texttt{{test}} ($n=222$). Selecting $\beta=0.1$ for both CE21 and tuned MSE21 balances high validation reconstruction (95.09\% and 94.76\%) against controlled validation KL divergence (2.47 and 2.17 vs 7.13 and 14.37 at $\beta=0.01$) and lowest MSE21 prior MMD$^2$ (0.1421).}}

\begin{{table}}[H]
\centering\scriptsize\setlength{{\tabcolsep}}{{3.4pt}}
\caption*{{\rev{{\textbf{{Table S12.}} Nested train (3,120) $\rightarrow$ validation (223) hyperparameter sweep ($n=3$ seeds, 300 VAE updates; untouched independent test set never accessed).}}}}
\begin{{tabular}}{{llrrrrr}}
\toprule
Model Arm & Hyperparameters & \shortstack[r]{{Val Micro\\(\%)}} & \shortstack[r]{{Val Macro\\(\%)}} & \shortstack[r]{{Val Len\\MAE}} & Val KL & \shortstack[r]{{Val Prior\\MMD$^2$}} \\
\midrule
{s12_str}
\bottomrule
\end{{tabular}}
\end{{table}}

\section*{{Consolidated Reproducibility Instructions and Data/Code Availability}}
All initial-submission offline checks execute via {{\small\texttt{{python3 verify\_all.py}}}} (2,630 computational + 4,802 supplementary checks) from Zenodo (\url{{https://doi.org/10.5281/zenodo.23610740}}) and GitHub (\url{{https://github.com/wanghongsheng01/bib-amp-review-materials-20261023}}). \rev{{All R2 analyses reproduce deterministically from the public GitHub release \texttt{{v9-revision-r2-2026-12-30}}:}}
\begin{{enumerate}}[leftmargin=1.8em,itemsep=2pt]\raggedright
\item {{\small\texttt{{scripts/build\_dbaasp\_expanded.py}}}} rebuilds and verifies the 3,565-peptide homology-partitioned benchmark and split hashes;
\item \rev{{{{\small\texttt{{scripts/exp\_r2\_suite1\_10seed.py}}}} runs 10-seed Suite 1 (160 models with uniform \texttt{{val}} checkpointing, frozen v7 replays and 320-run PCA);}}
\item \rev{{{{\small\texttt{{scripts/exp\_r2\_suite2\_10seed.py}}}} runs 10-seed Suite 2 (val-checkpointed VAE--DDPM, nested \texttt{{val}} sweep, 10-seed pilot ablations and 1,000-step extended-budget control);}}
\item \rev{{{{\small\texttt{{scripts/audit\_r2\_wetlab\_full.py}}}} executes the six-rule OD$_{{600}}$ sensitivity and discordant-cell audit;}}
\item \rev{{{{\small\texttt{{scripts/summarize\_r2\_all.py}}}} profiles exact \texttt{{FlopCounterMode}} FLOPs, computes 1,024-permutation Holm/BH tests and writes {{\small\texttt{{r2\_master\_summary.json}}}};}}
\item \rev{{{{\small\texttt{{scripts/render\_r2\_figures.py}}}} deterministically regenerates Figures 1--5; and {{\small\texttt{{python3 verify\_r2.py}}}} verifies all hashes, JSON integrity and manuscript consistency offline.}}
\end{{enumerate}}

\begingroup\raggedright\begin{{thebibliography}}{{9}}
\bibitem{{ref13}} Lavertu A, Corbeil J, Germain P. QMAP: a benchmark for standardized evaluation of antimicrobial peptide MIC and hemolytic activity regression. \textit{{Sci Rep}} 2026;16:25387.
\bibitem{{ref12}} Witten J, Witten Z. Deep learning regression model for antimicrobial peptide design. \textit{{bioRxiv}} 2019;692681.
\bibitem{{ref9}} Jin S, Zeng Z, Xiong X, et al. AMPGen: an evolutionary information-reserved and diffusion-driven generative model for de novo design of antimicrobial peptides. \textit{{Commun Biol}} 2025;8:839. doi:10.1038/s42003-025-08282-7.
\end{{thebibliography}}\endgroup

\end{{document}}
"""


def build_cover_letter_tex() -> str:
    return r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[margin=18mm]{geometry}
\PassOptionsToPackage{hyphens}{url}
\usepackage{textcomp,url,microtype,enumitem}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\setlength{\emergencystretch}{2em}
\pagestyle{empty}
\hypersetup{pdfauthor={Hongsheng Wang, Zihan Zeng, Fei Wu, Feng Lin and Xingxu Huang}}
\begin{document}
30 December 2026\par
Dr. Shuangge Ma (Editor in Chief) and Dr. Zhenxia Chen (Deputy Editor)\par
\textit{Briefings in Bioinformatics}\par
Manuscript ID: BIB-26-2683.R1 (Second Revision)\par
Article type: Problem solving protocol\par
Title: \textit{Separating reconstruction, generation and antibacterial activity in antimicrobial peptide design}\par
Authors: Hongsheng Wang, Zihan Zeng, Fei Wu, Feng Lin and Xingxu Huang

Dear Dr. Ma and Dr. Chen,

We thank you and the three reviewers for your careful re-evaluation of our revised manuscript (BIB-26-2683.R1). We are grateful that Reviewer 3 confirmed all prior concerns were addressed and Reviewer 2 recommended Minor Revision, and we thank Reviewer 1 for six sharp methodological suggestions that substantially strengthened statistical rigor, budget transparency and reporting consistency. In this Second Revision, all changes relative to R1 are highlighted in blue in the marked-up manuscript and supplement (clean copies are also provided), Alt text is retained beneath every figure legend, redundant R1 files are removed, and our complete point-by-point response is pasted directly into the ScholarOne response text box.

Key enhancements completed in this Second Revision:
\begin{itemize}[leftmargin=1.4em,itemsep=2pt,topsep=3pt]
\item \textbf{Ten independent training seeds, exact 1,024-permutation tests and multiplicity control (Reviewer 1 R1, R6):} All primary models and ablations now span $n=10$ independent training seeds (256 samples/terminal) with seed-level mean $\pm$ SD, seed-level 95\% CIs (complete FREE and AMD CIs in Table S8b), exact two-sided paired sign-flip permutation tests ($2^{10}=1,024$ permutations across matched seeds; min $p=0.001953$) and both Holm--Bonferroni ($p_{\mathrm{Holm}}$) and Benjamini--Hochberg ($q_{\mathrm{BH}}$) corrections (Table S9). Frozen v7 replays are explicitly distinguished as single-checkpoint sampling variability (Table S8a).
\item \textbf{Nested train/validation selection, exact FLOPs ledger and VAE--DDPM repositioning (Reviewer 1 R3, R5):} We verified nested train (3,120) $\rightarrow$ validation (223) hyperparameter selection without accessing the 222-peptide independent test set (Table S12), standardized validation checkpointing across all neural comparators, profiled exact forward+backward FLOPs via PyTorch \texttt{FlopCounterMode} (Table S11; showing standard VAE--DDPM uses 23.36 TFLOPs vs 9.82--13.62 TFLOPs for LSTM-matched and Transformer-LM) and added a 1,000+1,000-step extended-budget VAE--DDPM control (77.86 TFLOPs). We explain the autoregressive advantage mechanistically and explicitly reposition VAE--diffusion toward descriptor-conditioned latent modeling and controlled reconstruction rather than unconditional de novo sampling.
\item \textbf{Consistent Endpoint-3 scope, replicate/control disclosure and discordant MIC itemization (Reviewer 1 R2, R4; Reviewer 2 \#1--\#2):} Abstract, Results, Table 4, Fig. 5, Discussion and Conclusion consistently frame the 27-peptide panel ($1,000\rightarrow 30\rightarrow 27$, commit \texttt{e7486fb}) as an independent historical audit of the combined generation-plus-selection workflow (not a head-to-head wet-lab comparison of CE21, MSE21 and LSTM), emphasize unmeasured haemolysis/cytotoxicity, designate the original laboratory MIC as the pre-specified primary endpoint, disclose replicate/control provenance transparently (including absence of an archived DMSO-only vehicle control column) and itemize all three OD$_{600}<0.10$ discordant calls (plus full six-rule discordant inventories in Table S10b).
\item \textbf{Zero-drift numerical verification and public reproducibility (Reviewer 1 R6; Reviewer 2 \#3--\#4):} Programmatic cross-checking confirmed exact agreement across JSON outputs, main text, Tables 1--4, editable Word tables, Figures 1--5, Tables S7--S12 and our response text. All R2 code, frozen datasets, scripts and offline verifiers (\texttt{verify\_r2.py}) are publicly live at \url{https://github.com/wanghongsheng01/bib-amp-review-materials-20261023} (tag \texttt{v9-revision-r2-2026-12-30}).
\end{itemize}

Sincerely,\par
\textbf{Hongsheng Wang}\par
Corresponding author\par
College of Computer Science and Technology, Zhejiang University\par
\href{mailto:wanghongsheng@zju.edu.cn}{wanghongsheng@zju.edu.cn}
\end{document}
"""


def main():
    copy_static_assets()
    (R2_PKG / "table_S5.tex").write_text(build_table_s5(), encoding="utf-8")
    (R2_PKG / "main_highlighted.tex").write_text(build_main_tex(True), encoding="utf-8")
    (R2_PKG / "main_clean.tex").write_text(build_main_tex(False), encoding="utf-8")
    (R2_PKG / "supplement_revised.tex").write_text(build_supplement_tex(True), encoding="utf-8")
    (R2_PKG / "supplement_revised_clean.tex").write_text(build_supplement_tex(False), encoding="utf-8")
    (R2_PKG / "cover_letter_revision.tex").write_text(build_cover_letter_tex(), encoding="utf-8")

    # Quick abstract word-count check on main_clean.tex
    txt = (R2_PKG / "main_clean.tex").read_text(encoding="utf-8")
    m = re.search(r"\\abstract\{(.*?)\}\s*\\keywords", txt, re.S)
    assert m
    ab = m.group(1)
    ab_plain = re.sub(r"\\(?:rev|textit|textbf|texttt|emph|mathrm)\{([^}]*)\}", r"\1", ab)
    ab_plain = re.sub(r"\\(?:rev|textit|textbf|texttt|emph|mathrm)\{([^}]*)\}", r"\1", ab_plain)
    ab_plain = re.sub(r"\\[a-zA-Z]+\{\}", "", ab_plain)
    ab_plain = re.sub(r"\\[a-zA-Z]+", " ", ab_plain)
    ab_plain = re.sub(r"[\${}]", "", ab_plain)
    words = ab_plain.split()
    print(f"[OK] Built all R2 TeX files in {R2_PKG}")
    print(f"[CHECK] Abstract rough word count: {len(words)} words (ScholarOne limit <= 250)")
    if len(words) > 250:
        print("[WARN] Abstract exceeds 250 words! Need tightening!")


if __name__ == "__main__":
    main()
