#!/usr/bin/env python3
"""Aggregate all R2 10-seed experiments, nested train/val sweep, extended-budget control,
measured FLOPs/compute ledger, wet-lab 6-rule audit, and multiple-comparison-corrected
seed-level statistics into a single frozen revision_results/r2_master_summary.json.

Every table, figure, text claim, and ScholarOne response number in BIB-26-2683.R2 is
derived deterministically from this single source of truth.
"""
from __future__ import annotations

import collections
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "github_repo/model/source/corrected_code/AMP_VAEflow"))
import metrics_suite as ms
import exp_r2_suite1_10seed as s1mod
from modules.vae import VAEModel
from modules.diff import UNet_conditional


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def bh_fdr(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(1.0, (m / float(rank + 1)) * pvals[idx])
        running_min = min(running_min, val)
        adj[idx] = running_min
    return adj


def measure_exact_flops() -> Dict[str, dict]:
    """Measure exact forward + backward FLOPs per update using PyTorch FlopCounterMode."""
    torch.manual_seed(0)
    out = {}

    def prof(fn):
        with FlopCounterMode(display=False) as fc_f:
            loss = fn()
        fwd = int(fc_f.get_total_flops())
        with FlopCounterMode(display=False) as fc_b:
            loss.backward()
        bwd = int(fc_b.get_total_flops())
        return {"fwd_flops": fwd, "bwd_flops": bwd, "step_flops": fwd + bwd,
                "step_gflops": round((fwd + bwd) / 1e9, 4)}

    for name, m in [
        ("LSTM_small", s1mod.FlexTerminalLSTM(32, 8, 64, 2, 0.0)),
        ("LSTM_matched", s1mod.FlexTerminalLSTM(64, 16, 320, 2, 0.15)),
        ("Transformer_LM", s1mod.TerminalTransformerLM(192, 4, 4, 768, 0.15)),
    ]:
        bx = torch.randint(0, 22, (32, 48))
        by = torch.randint(0, 21, (32, 48))
        bl = torch.randint(0, 2, (32,))
        params = sum(p.numel() for p in m.parameters())
        res = prof(lambda m=m, bx=bx, by=by, bl=bl, name=name: F.cross_entropy((m(bx, bl)[0] if name != "Transformer_LM" else m(bx, bl)).transpose(1, 2), by))
        res["params"] = params
        res["batch_size"] = 32
        out[name] = res

    gv = s1mod.SeqGRUVAE()
    gx = torch.randint(0, 21, (32, 48))
    gl = torch.randint(0, 2, (32,))
    res = prof(lambda: F.cross_entropy(gv.decode(gv.encode(gx, gl)[0], gl).reshape(-1, 21), gx.reshape(-1)))
    res["params"] = sum(p.numel() for p in gv.parameters())
    res["batch_size"] = 32
    out["SeqGRUVAE"] = res

    vae = VAEModel(out_dim=21, con_dim=3, latent_size=16, sqz_prior=False, cond_drop=False, use_prior_flow=True, device="cpu")
    bx_c = torch.randint(0, 21, (32, 48))
    bg_c = torch.randn(32, 3, 48)
    bh_c = torch.randn(32, 9)
    def _vfn():
        v = vae.vae
        z, mu, ls = v.encoder(v.word_emb(bx_c.T).permute(1, 2, 0), v.g_pre_net(bg_c), bh_c)
        raw = v.decoder(z)
        zp = v.prior_flow(z, bg_c)
        return F.cross_entropy(raw, bx_c, reduction="sum") / bx_c.numel() + 0.1 * (torch.distributions.Normal(mu, ls.exp()).log_prob(z) - v.prior_dist.log_prob(zp)).sum() / bx_c.numel()
    res = prof(_vfn)
    res["params"] = sum(p.numel() for p in vae.parameters())
    res["batch_size"] = 32
    out["VAEModel"] = res

    unet = UNet_conditional(c_in=2, c_out=2, num_class1=2, num_class2=2)
    ux = torch.randn(8, 2, 16, 48)
    ut = torch.randint(1, 999, (8,))
    uy = torch.randint(0, 2, (8,))
    res = prof(lambda: F.mse_loss(unet(ux, ut, uy), ux))
    res["params"] = sum(p.numel() for p in unet.parameters())
    res["batch_size"] = 8
    out["UNet_DDPM"] = res
    return out


def summarize_suite1(s1: dict) -> dict:
    out = {}
    metrics_list = [
        "MMD2", "MMD2_5_48", "AA_JS", "AA_L1", "Pair_JS", "Pair_L1",
        "Tri_JS", "Length_KS", "w1_charge", "w1_mu_H", "w1_hydrophobicity",
        "w1_boman", "nn_mean", "nn_p95", "frac_ge70", "exact_copy_frac",
        "internal_diversity", "frac_len_lt5",
    ]
    for cohort in ("pilot", "expanded"):
        out[cohort] = {}
        for mname, mdata in s1[cohort]["models"].items():
            entry = {
                "params": mdata["params"],
                "n_seeds": len(mdata["runs"]["FREE"]),
                "best_steps": [r.get("best_step") for r in mdata["runs"]["FREE"]],
                "best_val_metrics": [r.get("best_val_metric") for r in mdata["runs"]["FREE"]],
                "FREE": {},
                "AMD": {},
                "recon": None,
            }
            for term in ("FREE", "AMD"):
                for mk in metrics_list:
                    vals = [r["eval"][mk] for r in mdata["runs"][term]]
                    entry[term][mk] = ms.summarize_seeds(vals)
            if mdata["recons"]:
                entry["recon"] = {
                    rk: ms.summarize_seeds([r[rk] for r in mdata["recons"]])
                    for rk in ("micro_pct", "macro_pct", "length_mae", "exact_pct")
                }
            out[cohort][mname] = entry

    # v7 frozen single-checkpoint replay (explicitly tagged as single-checkpoint sampling variability)
    v7_out = {}
    for k, v in s1["v7_checkpoint_replay"].items():
        v7_out[k] = {}
        for term in ("FREE", "AMD"):
            v7_out[k][term] = {
                mk: ms.summarize_seeds([r["dev"][mk] for r in v[term]])
                for mk in ("MMD2", "MMD2_5_48", "Tri_JS", "w1_mu_H", "nn_mean", "frac_ge70", "internal_diversity", "frac_len_lt5")
            }
    out["v7_single_checkpoint_replay"] = v7_out
    return out


def summarize_suite2(s2: dict) -> dict:
    by_cond = collections.defaultdict(list)
    for r in s2["runs"]:
        j = r["job"]
        du = 0 if j["cohort"] == "pilot" else (j.get("ddpm_updates", 0) if j.get("run_ddpm") else 0)
        key = (j["group"], j["cohort"], j["arm"], j["kl_beta"], j.get("mse_scale", 0.5),
               j.get("lr", 5e-4), j.get("mask_pad", False), j.get("vae_updates", 300), du)
        by_cond[key].append(r)

    s2_sum = {}
    for key in sorted(by_cond.keys()):
        runs = sorted(by_cond[key], key=lambda x: x["job"]["seed"])
        grp, coh, arm, beta, msc, lr, mpad, vu, du = key
        label = f"{grp}__{coh}_{arm}_b{beta}_sc{msc}_lr{lr}_pm{int(mpad)}_v{vu}_d{du}"
        entry = {
            "group": grp, "cohort": coh, "arm": arm, "kl_beta": beta,
            "mse_scale": msc, "lr": lr, "mask_pad": mpad,
            "vae_updates": vu, "ddpm_updates": du, "n_seeds": len(runs),
            "seeds": [r["job"]["seed"] for r in runs],
            "best_vae_steps": [r.get("best_vae_step") for r in runs],
            "best_ddpm_steps": [r.get("best_ddpm_step") for r in runs],
            "mean_elapsed_s": round(float(np.mean([r["elapsed_s"] for r in runs])), 1),
            "micro_pct": ms.summarize_seeds([r["recon"]["micro_pct"] for r in runs]),
            "macro_pct": ms.summarize_seeds([r["recon"]["macro_pct"] for r in runs]),
            "length_mae": ms.summarize_seeds([r["recon"]["length_mae"] for r in runs]),
            "exact_pct": ms.summarize_seeds([r["recon"]["exact_pct"] for r in runs]),
            "oracle_len_micro_pct": ms.summarize_seeds([r["recon"]["oracle_len_micro_pct"] for r in runs]),
            "prior_FREE_MMD2": ms.summarize_seeds([r["prior_gen"]["FREE"]["MMD2"] for r in runs]),
            "prior_AMD_MMD2": ms.summarize_seeds([r["prior_gen"]["AMD"]["MMD2"] for r in runs]),
        }
        if runs[0].get("final_val_elbo") is not None:
            entry["best_val_elbo"] = ms.summarize_seeds([r["best_val_elbo"] for r in runs])
            entry["final_val_kl"] = ms.summarize_seeds([r["final_val_kl"] for r in runs])
        if runs[0].get("ddpm_gen") is not None and all(r.get("ddpm_gen") is not None for r in runs):
            for tname in ("FREE", "AMD"):
                for mk in ("MMD2", "MMD2_5_48", "AA_JS", "AA_L1", "Pair_JS", "Pair_L1", "Tri_JS",
                           "Length_KS", "w1_charge", "w1_mu_H", "w1_hydrophobicity", "w1_boman",
                           "nn_mean", "nn_p95", "frac_ge70", "exact_copy_frac",
                           "internal_diversity", "frac_len_lt5"):
                    entry[f"ddpm_{tname}_{mk}"] = ms.summarize_seeds([r["ddpm_gen"][tname][mk] for r in runs])
        s2_sum[label] = entry
    return s2_sum, by_cond


def run_paired_families(s1: dict, s2_by_cond: dict) -> dict:
    """Compute paired seed-level statistical tests (n=10 matched seeds, 2^10 = 1,024 exact sign-flip
    permutations) grouped into two prespecified families (Endpoint-1 Reconstruction & Endpoint-2
    Generation), with Holm-Bonferroni FWER and Benjamini-Hochberg FDR adjustments on BOTH paired-t
    and exact sign-flip permutation p-values."""
    def s1_vals(coh, model, term, mk):
        return [r["eval"][mk] for r in s1[coh]["models"][model]["runs"][term]]

    def s1_rec(coh, model, mk):
        return [r[mk] for r in s1[coh]["models"][model]["recons"]]

    def s2_runs(grp, coh, arm, beta, msc=0.5, lr=5e-4, mpad=False, vu=300, du=300):
        key = (grp, coh, arm, beta, msc, lr, mpad, vu, du)
        return sorted(s2_by_cond[key], key=lambda x: x["job"]["seed"])

    # Family 1: Endpoint-1 Reconstruction (all n=10 matched training seeds, 1,024 exact sign-flips)
    fam1_specs = [
        ("CE21 vs MSE21 (beta=0.01)", "Pilot dev micro (%)",
         [r["recon"]["micro_pct"] for r in s2_runs("pilot_kl_sweep_10seed", "pilot", "CE21", 0.01, 0.5, 5e-4, False, 220, 0)],
         [r["recon"]["micro_pct"] for r in s2_runs("pilot_kl_sweep_10seed", "pilot", "MSE21", 0.01, 0.5, 5e-4, False, 220, 0)]),
        ("CE21 vs MSE21 tuned (beta=0.01)", "Pilot dev macro recall (%)",
         [r["recon"]["macro_pct"] for r in s2_runs("pilot_kl_sweep_10seed", "pilot", "CE21", 0.01, 0.5, 5e-4, False, 220, 0)],
         [r["recon"]["macro_pct"] for r in s2_runs("pilot_mse_tuned_10seed", "pilot", "MSE21", 0.01, 10.5, 2e-3, False, 220, 0)]),
        ("CE21 pad-masked vs unmasked (beta=1.0)", "Pilot oracle micro (%)",
         [r["recon"]["oracle_len_micro_pct"] for r in s2_runs("pilot_pad_ablation_10seed", "pilot", "CE21", 1.0, 0.5, 5e-4, True, 220, 0)],
         [r["recon"]["oracle_len_micro_pct"] for r in s2_runs("pilot_kl_sweep_10seed", "pilot", "CE21", 1.0, 0.5, 5e-4, False, 220, 0)]),
        ("CE21 vs MSE21 tuned (beta=0.1)", "Expanded test micro (%)",
         [r["recon"]["micro_pct"] for r in s2_runs("expanded_main_10seed", "expanded", "CE21", 0.1, 0.5, 5e-4, False, 300, 300)],
         [r["recon"]["micro_pct"] for r in s2_runs("expanded_main_10seed", "expanded", "MSE21", 0.1, 10.5, 2e-3, False, 300, 300)]),
        ("CE21 vs MSE21 tuned (beta=0.1)", "Expanded test macro recall (%)",
         [r["recon"]["macro_pct"] for r in s2_runs("expanded_main_10seed", "expanded", "CE21", 0.1, 0.5, 5e-4, False, 300, 300)],
         [r["recon"]["macro_pct"] for r in s2_runs("expanded_main_10seed", "expanded", "MSE21", 0.1, 10.5, 2e-3, False, 300, 300)]),
        ("GRU-VAE CE21 vs MSE21", "Expanded test micro (%)",
         s1_rec("expanded", "SeqGRUVAE_CE21", "micro_pct"),
         s1_rec("expanded", "SeqGRUVAE_MSE21", "micro_pct")),
    ]

    # Family 2: Endpoint-2 De Novo Generation (all n=10 matched training seeds, 1,024 exact sign-flips)
    ce_exp_ddpm = s2_runs("expanded_main_10seed", "expanded", "CE21", 0.1, 0.5, 5e-4, False, 300, 300)
    mse_exp_ddpm = s2_runs("expanded_main_10seed", "expanded", "MSE21", 0.1, 10.5, 2e-3, False, 300, 300)
    fam2_specs = [
        ("LSTM-matched vs CE21-DDPM (beta=0.1)", "Expanded FREE MMD2",
         s1_vals("expanded", "LSTM_matched", "FREE", "MMD2"),
         [r["ddpm_gen"]["FREE"]["MMD2"] for r in ce_exp_ddpm]),
        ("Transformer-LM vs CE21-DDPM (beta=0.1)", "Expanded FREE MMD2",
         s1_vals("expanded", "Transformer_LM", "FREE", "MMD2"),
         [r["ddpm_gen"]["FREE"]["MMD2"] for r in ce_exp_ddpm]),
        ("LSTM-matched vs MSE21-DDPM tuned", "Expanded FREE MMD2",
         s1_vals("expanded", "LSTM_matched", "FREE", "MMD2"),
         [r["ddpm_gen"]["FREE"]["MMD2"] for r in mse_exp_ddpm]),
        ("LSTM-small vs GRU-VAE CE21", "Expanded FREE MMD2",
         s1_vals("expanded", "LSTM_small", "FREE", "MMD2"),
         s1_vals("expanded", "SeqGRUVAE_CE21", "FREE", "MMD2")),
        ("LSTM-small vs Unigram", "Expanded FREE Tri JS (bits)",
         s1_vals("expanded", "LSTM_small", "FREE", "Tri_JS"),
         s1_vals("expanded", "Unigram", "FREE", "Tri_JS")),
        ("LSTM-matched vs Unigram", "Expanded FREE Tri JS (bits)",
         s1_vals("expanded", "LSTM_matched", "FREE", "Tri_JS"),
         s1_vals("expanded", "Unigram", "FREE", "Tri_JS")),
        ("Transformer-LM vs Unigram", "Expanded FREE Tri JS (bits)",
         s1_vals("expanded", "Transformer_LM", "FREE", "Tri_JS"),
         s1_vals("expanded", "Unigram", "FREE", "Tri_JS")),
        ("LSTM-small vs Unigram", "Expanded FREE W1(mu_H)",
         s1_vals("expanded", "LSTM_small", "FREE", "w1_mu_H"),
         s1_vals("expanded", "Unigram", "FREE", "w1_mu_H")),
        ("Transformer-LM vs Unigram", "Expanded FREE W1(mu_H)",
         s1_vals("expanded", "Transformer_LM", "FREE", "w1_mu_H"),
         s1_vals("expanded", "Unigram", "FREE", "w1_mu_H")),
        ("GRU-VAE CE21 vs MSE21", "Expanded AMD >=70% NW mem.",
         s1_vals("expanded", "SeqGRUVAE_CE21", "AMD", "frac_ge70"),
         s1_vals("expanded", "SeqGRUVAE_MSE21", "AMD", "frac_ge70")),
    ]

    def eval_family(specs):
        rows = []
        for comp, endpoint, va, vb in specs:
            assert len(va) == len(vb) == 10, f"{comp}: expected 10 seeds, got {len(va)}, {len(vb)}"
            t = ms.paired_seed_test(va, vb)
            diff_stats = ms.summarize_seeds([a - b for a, b in zip(va, vb)])
            rows.append({
                "comparison": comp,
                "endpoint": endpoint,
                "n_seeds": len(va),
                "n_permutations": 1 << len(va),
                "mean_a": round(float(np.mean(va)), 6),
                "mean_b": round(float(np.mean(vb)), 6),
                "mean_diff": round(t["mean_diff_a_minus_b"], 6),
                "sd_diff": round(t["sd_diff"], 6),
                "ci95_diff": [round(diff_stats["ci95_lo"], 6), round(diff_stats["ci95_hi"], 6)],
                "paired_t": round(t["paired_t"], 3),
                "p_t_raw": t["paired_t_p"],
                "p_perm_raw": t["exact_perm_p"],
            })
        t_holm = holm_bonferroni([r["p_t_raw"] for r in rows])
        t_bh = bh_fdr([r["p_t_raw"] for r in rows])
        p_holm = holm_bonferroni([r["p_perm_raw"] for r in rows])
        p_bh = bh_fdr([r["p_perm_raw"] for r in rows])
        for i, r in enumerate(rows):
            r["p_t_holm"] = t_holm[i]
            r["q_t_bh"] = t_bh[i]
            r["p_perm_holm"] = p_holm[i]
            r["q_perm_bh"] = p_bh[i]
        return rows

    return {
        "permutation_definition": "Exact two-sided paired sign-flip permutation test with independent training seed as the permutation unit (n = 10 matched seeds; complete enumeration of all 2^10 = 1,024 sign assignments; minimum attainable two-sided p = 2/1,024 = 0.001953).",
        "multiple_comparison_methods": "Holm-Bonferroni family-wise error rate (FWER) adjustment and Benjamini-Hochberg false discovery rate (FDR) adjustment applied separately within each prespecified comparison family (Family 1: Endpoint-1 reconstruction, m = 6; Family 2: Endpoint-2 de novo generation, m = 10).",
        "family1_reconstruction": eval_family(fam1_specs),
        "family2_generation": eval_family(fam2_specs),
    }


def main():
    s1 = json.loads((ROOT / "revision_results/r2_suite1_10seed.json").read_text())
    s2 = json.loads((ROOT / "revision_results/r2_suite2_10seed.json").read_text())
    wl = json.loads((ROOT / "revision_results/r2_wetlab_deep_audit.json").read_text())
    sp = json.loads((ROOT / "revision_data/dbaasp_expanded/split_audit.json").read_text())

    # v7 1,000-step CE21 AA support vs recall Spearman
    v7_s1c = list(csv.DictReader((ROOT / "github_repo/supplement/tables/Table_S1c_reconstruction_by_amino_acid.csv").open()))
    tr_sup, dev_rec = {}, {}
    for row in v7_s1c:
        if row["method"] != "CE21_DDPM":
            continue
        if row["split"] == "train":
            tr_sup[row["amino_acid"]] = int(row["target_residues"])
        elif row["split"] == "development":
            dev_rec[row["amino_acid"]] = float(row["recall"])
    aas = sorted(dev_rec.keys())
    v7_rho, v7_p = spearmanr([tr_sup[a] for a in aas], [dev_rec[a] for a in aas])

    flops = measure_exact_flops()
    s1_sum = summarize_suite1(s1)
    s2_sum, s2_by_cond = summarize_suite2(s2)
    paired = run_paired_families(s1, s2_by_cond)

    # Compute budget ledger for Expanded DBAASP (n_train = 3,120)
    n_train = sp["splits"]["train"]["total"]
    budget_ledger = [
        {
            "model": "Unigram / Bigram / Trigram Markov",
            "params": 0, "batch_size": "Closed-form MLE", "updates": 0, "epochs": 1.0,
            "step_gflops": 0.0, "total_tflops": 0.0,
            "hp_search_budget": "Fixed Laplace smoothing (alpha=0.5; trigram alpha2=0.2, backoff<3); 0 test evaluations",
            "selection_protocol": "Direct empirical count estimation on train split only (no early stopping)",
        },
        {
            "model": "LSTM-small",
            "params": flops["LSTM_small"]["params"], "batch_size": 32, "updates": 800,
            "epochs": round(800 * 32 / n_train, 2),
            "step_gflops": flops["LSTM_small"]["step_gflops"],
            "total_tflops": round(flops["LSTM_small"]["step_gflops"] * 800 / 1000.0, 3),
            "hp_search_budget": "Fixed architecture matching v7 (hidden=64, 2 layers, LR 1e-3); 1 config, 8 val checkpoints/seed",
            "selection_protocol": "Best validation token NLL on expanded val (n=223) checked every 100 updates (steps 100..800); test untouched",
            "mean_best_step": round(float(np.mean(s1_sum["expanded"]["LSTM_small"]["best_steps"])), 1),
        },
        {
            "model": "LSTM-matched",
            "params": flops["LSTM_matched"]["params"], "batch_size": 32, "updates": 800,
            "epochs": round(800 * 32 / n_train, 2),
            "step_gflops": flops["LSTM_matched"]["step_gflops"],
            "total_tflops": round(flops["LSTM_matched"]["step_gflops"] * 800 / 1000.0, 3),
            "hp_search_budget": "Capacity-matched to VAE encoder/decoder (hidden=320, 2 layers, dropout 0.15, LR 8e-4); 1 config, 8 val checkpoints/seed",
            "selection_protocol": "Best validation token NLL on expanded val (n=223) checked every 100 updates (steps 100..800); test untouched",
            "mean_best_step": round(float(np.mean(s1_sum["expanded"]["LSTM_matched"]["best_steps"])), 1),
        },
        {
            "model": "Transformer-LM",
            "params": flops["Transformer_LM"]["params"], "batch_size": 32, "updates": 800,
            "epochs": round(800 * 32 / n_train, 2),
            "step_gflops": flops["Transformer_LM"]["step_gflops"],
            "total_tflops": round(flops["Transformer_LM"]["step_gflops"] * 800 / 1000.0, 3),
            "hp_search_budget": "Capacity-matched causal transformer (4 layers, d=192, 4 heads, FFN 768, dropout 0.15, LR 5e-4); 1 config, 8 val checkpoints/seed",
            "selection_protocol": "Best validation token NLL on expanded val (n=223) checked every 100 updates (steps 100..800); test untouched",
            "mean_best_step": round(float(np.mean(s1_sum["expanded"]["Transformer_LM"]["best_steps"])), 1),
        },
        {
            "model": "GRU-VAE (CE21 / MSE21)",
            "params": flops["SeqGRUVAE"]["params"], "batch_size": 32, "updates": 600,
            "epochs": round(600 * 32 / n_train, 2),
            "step_gflops": flops["SeqGRUVAE"]["step_gflops"],
            "total_tflops": round(flops["SeqGRUVAE"]["step_gflops"] * 600 / 1000.0, 3),
            "hp_search_budget": "Capacity-matched non-diffusion recurrent VAE (2L biGRU + 2L GRU, z=64, beta=0.1, LR 1e-3); 2 objectives, 8 val checkpoints/seed",
            "selection_protocol": "Best validation ELBO on expanded val (n=223) checked every 75 updates (steps 75..600); test untouched",
            "mean_best_step_ce21": round(float(np.mean(s1_sum["expanded"]["SeqGRUVAE_CE21"]["best_steps"])), 1),
            "mean_best_step_mse21": round(float(np.mean(s1_sum["expanded"]["SeqGRUVAE_MSE21"]["best_steps"])), 1),
        },
        {
            "model": "VAE-DDPM (standard: 300+300)",
            "params": flops["VAEModel"]["params"] + flops["UNet_DDPM"]["params"],
            "batch_size": "32 (VAE) / 8 (DDPM)", "updates": "300 VAE + 300 DDPM",
            "epochs": f"{round(300*32/n_train,2)} VAE / {round(300*8/n_train,2)} DDPM",
            "step_gflops": f"{flops['VAEModel']['step_gflops']} VAE / {flops['UNet_DDPM']['step_gflops']} DDPM",
            "total_tflops": round((flops["VAEModel"]["step_gflops"] * 300 + flops["UNet_DDPM"]["step_gflops"] * 300) / 1000.0, 3),
            "hp_search_budget": "9-config grid (beta in {0.01,0.1,1.0} x {CE21, MSE21 def, MSE21 tuned alpha=10.5/LR 2e-3}) selected strictly on pilot dev and verified via nested expanded val (n=223); 0 test evaluations during tuning",
            "selection_protocol": "Best validation ELBO (VAE, every 50 steps) and best validation denoising MSE (DDPM, every 50 steps) on expanded val (n=223); test evaluated once",
        },
        {
            "model": "VAE-DDPM (extended: 1000+1000)",
            "params": flops["VAEModel"]["params"] + flops["UNet_DDPM"]["params"],
            "batch_size": "32 (VAE) / 8 (DDPM)", "updates": "1000 VAE + 1000 DDPM",
            "epochs": f"{round(1000*32/n_train,2)} VAE / {round(1000*8/n_train,2)} DDPM",
            "step_gflops": f"{flops['VAEModel']['step_gflops']} VAE / {flops['UNet_DDPM']['step_gflops']} DDPM",
            "total_tflops": round((flops["VAEModel"]["step_gflops"] * 1000 + flops["UNet_DDPM"]["step_gflops"] * 1000) / 1000.0, 3),
            "hp_search_budget": "Extended-budget sensitivity check (>5.7x Transformer-LM and >7.9x LSTM-matched FLOPs) for tuned CE21 & MSE21 (beta=0.1); 3 seeds",
            "selection_protocol": "Best validation ELBO (VAE, every 100 steps) and best validation denoising MSE (DDPM, every 100 steps) on expanded val (n=223); test evaluated once",
        },
    ]

    master = {
        "version": "BIB-26-2683.R2",
        "expanded_split_audit": sp,
        "v7_aa_support_recall_spearman": {"rho": round(float(v7_rho), 4), "p_value": float(v7_p)},
        "r2_10seed_aa_support_recall_spearman": s2["aa_support_vs_recall_spearman_10seed"],
        "suite1_metric_correlation": s1["metric_correlation_audit"],
        "exact_flops_profile": flops,
        "compute_budget_ledger": budget_ledger,
        "suite1_summary": s1_sum,
        "suite2_summary": s2_sum,
        "paired_statistical_tests": paired,
        "wetlab_audit": {k: v for k, v in wl.items() if k != "peptide_profiles"},
        "wetlab_peptide_profiles": wl["peptide_profiles"],
    }
    out_path = ROOT / "revision_results/r2_master_summary.json"
    out_path.write_text(json.dumps(master, indent=2) + "\n")

    # Print crisp verification tables
    print("\n================ R2 EXPANDED INDEPENDENT TEST (n=10 SEEDS, 256/TERM) ================")
    for m in ("Unigram", "Bigram_Markov", "Trigram_Markov", "LSTM_small", "LSTM_matched", "Transformer_LM", "SeqGRUVAE_CE21", "SeqGRUVAE_MSE21"):
        e = s1_sum["expanded"][m]
        print(f"{m:15s} | F_MMD2={e['FREE']['MMD2']['mean']:.5f}±{e['FREE']['MMD2']['sd']:.5f} [{e['FREE']['MMD2']['ci95_lo']:.5f},{e['FREE']['MMD2']['ci95_hi']:.5f}] | "
              f"A_MMD2={e['AMD']['MMD2']['mean']:.5f}±{e['AMD']['MMD2']['sd']:.5f} | F_Tri={e['FREE']['Tri_JS']['mean']:.4f} | F_muH={e['FREE']['w1_mu_H']['mean']:.4f} | "
              f"F_q={e['FREE']['w1_charge']['mean']:.3f} | A_NN={e['AMD']['nn_mean']['mean']:.3f} | A>=70={100*e['AMD']['frac_ge70']['mean']:.1f}% | A_Div={e['AMD']['internal_diversity']['mean']:.3f} | F<5={100*e['FREE']['frac_len_lt5']['mean']:.1f}%")
    for k, e in sorted(s2_sum.items()):
        if e["group"] in ("expanded_main_10seed", "expanded_budget_extended"):
            print(f"{k[:44]:44s} (n={e['n_seeds']}) | micro={e['micro_pct']['mean']:.2f}±{e['micro_pct']['sd']:.2f}% macro={e['macro_pct']['mean']:.2f}±{e['macro_pct']['sd']:.2f}% | "
                  f"DDPM F={e['ddpm_FREE_MMD2']['mean']:.5f}±{e['ddpm_FREE_MMD2']['sd']:.5f} A={e['ddpm_AMD_MMD2']['mean']:.5f}±{e['ddpm_AMD_MMD2']['sd']:.5f} | "
                  f"F_Tri={e['ddpm_FREE_Tri_JS']['mean']:.4f} F_muH={e['ddpm_FREE_w1_mu_H']['mean']:.4f} F_q={e['ddpm_FREE_w1_charge']['mean']:.3f} | "
                  f"A_NN={e['ddpm_AMD_nn_mean']['mean']:.3f} A>=70={100*e['ddpm_AMD_frac_ge70']['mean']:.1f}% A_Div={e['ddpm_AMD_internal_diversity']['mean']:.3f} F<5={100*e['ddpm_FREE_frac_len_lt5']['mean']:.1f}%")

    print("\n================ PAIRED SEED-LEVEL TESTS (n=10, 1,024 SIGN-FLIPS) ================")
    for fname in ("family1_reconstruction", "family2_generation"):
        print(f"--- {fname} ---")
        for r in paired[fname]:
            print(f"  {r['comparison']:38s} | {r['endpoint']:28s} | diff={r['mean_diff']:+.5f} | t={r['paired_t']:6.2f} | "
                  f"p_t={r['p_t_raw']:.4g} (Holm={r['p_t_holm']:.4g}) | p_perm={r['p_perm_raw']:.4g} (Holm={r['p_perm_holm']:.4g}, BH={r['q_perm_bh']:.4g})")

    print(f"\n[OK] Saved {out_path}")


if __name__ == "__main__":
    main()
