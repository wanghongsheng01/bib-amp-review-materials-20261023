#!/usr/bin/env python3
"""R2 Suite 2 (10-seed VAE-DDPM, Nested Train/Val Sweep, and Compute-Extended Control)
for BIB-26-2683.R2 (addressing Reviewer 1 R1, R3, R5, R6).

Blocks:
  A. expanded_main_10seed (40 jobs: 4 arms x 10 independent seeds [222..1111]):
       - CE21 (beta=0.1), MSE21 tuned (beta=0.1, alpha=10.5, lr=2e-3),
         CE21 (beta=1.0), MSE21 default (beta=1.0, alpha=0.5, lr=5e-4)
       - 300 VAE updates (eval val n=223 ELBO every 50 steps; best-val VAE checkpoint retained)
       - 300 DDPM updates on Apple MPS (eval val n=223 denoising MSE every 50 steps;
         best-val DDPM checkpoint retained)
       - 256 generated samples per terminal (matching Suite 1's 256/terminal!)
       - Untouched 222-peptide independent test set evaluated strictly ONCE after training.
  B. nested_val_sweep (27 jobs: 9 configs x 3 seeds [222, 333, 444]):
       - Sweeps CE21, MSE21 default, MSE21 tuned across beta in {0.01, 0.1, 1.0}
         STRICTLY on expanded train (3,120) -> val (223) with ZERO access to test (222),
         confirming nested hyperparameter selection without test-set leakage.
  C. pilot_ablations_10seed (110 jobs: 11 Table 2 / Fig 2A pilot rows x 10 seeds [222..1111]):
       - Reuses exact cached R1 seeds [222, 333, 444] and appends 7 new seeds [555..1111]
         so every paired statistical test in Table S9 has n=10 matched seeds (2^10 = 1,024
         exact sign-flip permutations, Holm-Bonferroni & BH-FDR).
  D. expanded_budget_extended (6 jobs: 2 tuned arms x 3 seeds [222, 333, 444]):
       - 1,000 VAE updates + 1,000 DDPM updates (77.86 TFLOPs = 7.9x LSTM-matched and
         5.7x Transformer-LM training FLOPs), val-checkpointed on val (223), 256 samples/terminal,
         evaluated strictly ONCE on untouched test (222).

Producer-consumer architecture:
  - 7 CPU workers (1 thread each) train VAEs and compute CPU metrics.
  - 1 dedicated MPS DDPM executor trains UNet_conditional and samples 256/terminal on MPS
    concurrently with zero MPS contention.
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import csv
import json
import math
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "revision_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHABET = "ARNDCEQGHILKMFPSTWYV"
PAD = 20
MAX_LEN = 48
N_GEN = 256
SEEDS_10 = [222, 333, 444, 555, 666, 777, 888, 999, 1010, 1111]
SEEDS_3 = [222, 333, 444]


def _parse_res_desc(raw_str: str, seq_len: int) -> List[List[float]]:
    try:
        val = json.loads(raw_str)
        if isinstance(val, list) and len(val) >= seq_len:
            return val[:seq_len]
    except Exception:
        pass
    import re
    nums = [float(x) for x in re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", raw_str)]
    return [nums[3 * i : 3 * i + 3] for i in range(seq_len)]


def load_descriptor_dataset(desc_csv: Path, cohort_csv: Path):
    seqs, res_list, glob_list, labels, terms = [], [], [], [], []
    with desc_csv.open() as fd, cohort_csv.open() as fc:
        for rd, rc in zip(csv.DictReader(fd), csv.DictReader(fc)):
            seq = rd["protein"]
            assert seq == rc["sequence"]
            seqs.append(seq)
            res_list.append(_parse_res_desc(rd["describe"], len(seq)))
            glob_list.append(json.loads(rd["point_describe"]))
            labels.append(int(rd["class"]))
            terms.append(rc["terminal_state"])
    return seqs, res_list, glob_list, labels, terms


def fit_scaler(res_list, glob_list):
    g_arr = np.array(glob_list, dtype=np.float64)
    g_mean = g_arr.mean(axis=0)
    g_std = np.where(g_arr.std(axis=0) > 0, g_arr.std(axis=0), 1.0)
    r_flat = np.array([row for seq_r in res_list for row in seq_r], dtype=np.float64)
    r_mean = r_flat.mean(axis=0)
    r_std = np.where(r_flat.std(axis=0) > 0, r_flat.std(axis=0), 1.0)
    return {"g_mean": g_mean, "g_std": g_std, "r_mean": r_mean, "r_std": r_std}


def tensorize(seqs, res_list, glob_list, labels, scaler):
    n = len(seqs)
    target = torch.full((n, MAX_LEN), PAD, dtype=torch.long)
    g = torch.zeros((n, 3, MAX_LEN), dtype=torch.float32)
    h_np = np.abs((np.array(glob_list, dtype=np.float64) - scaler["g_mean"]) / scaler["g_std"])
    for i, (s, rmat) in enumerate(zip(seqs, res_list)):
        for t, ch in enumerate(s):
            target[i, t] = ALPHABET.index(ch)
        arr = (np.array(rmat, dtype=np.float64) - scaler["r_mean"]) / scaler["r_std"]
        g[i, :, :len(s)] = torch.tensor(arr.T, dtype=torch.float32)
    h = torch.tensor(h_np, dtype=torch.float64)
    lbl = torch.tensor(labels, dtype=torch.long)
    return target, g, h, lbl


def joint_decode_bkt(score_b_21_48: torch.Tensor) -> List[str]:
    scores = score_b_21_48.transpose(1, 2)  # (B, 48, 21)
    body, aa = scores[:, :, :20].max(-1)
    pad = scores[:, :, 20]
    base = pad.sum(1, keepdim=True)
    lscores = base + torch.cat([torch.zeros_like(base), (body - pad).cumsum(1)], dim=1)
    lengths = lscores.argmax(1).tolist()
    aa_list = aa.tolist()
    return ["".join(ALPHABET[row[k]] for k in range(L)) for L, row in zip(lengths, aa_list)]


def eval_recon(pred_seqs, true_seqs):
    total_res = sum(len(s) for s in true_seqs)
    correct_res = 0
    exact = 0
    len_err = 0
    aa_tot = collections.Counter()
    aa_ok = collections.Counter()
    for p, t in zip(pred_seqs, true_seqs):
        if p == t:
            exact += 1
        len_err += abs(len(p) - len(t))
        for i, ch in enumerate(t):
            aa_tot[ch] += 1
            if i < len(p) and p[i] == ch:
                correct_res += 1
                aa_ok[ch] += 1
    supported = [c for c in ALPHABET if aa_tot[c] > 0]
    macro = sum(aa_ok[c] / aa_tot[c] for c in supported) / len(supported)
    per_aa = {c: {"support": aa_tot[c], "correct": aa_ok[c], "recall": aa_ok[c] / aa_tot[c] if aa_tot[c] else None} for c in ALPHABET}
    return {
        "micro_pct": 100.0 * correct_res / total_res,
        "macro_pct": 100.0 * macro,
        "length_mae": len_err / len(true_seqs),
        "exact_pct": 100.0 * exact / len(true_seqs),
        "exact_count": exact,
        "correct_residues": correct_res,
        "total_residues": total_res,
        "per_aa": per_aa,
    }


def _vae_loss(vae, bx, bg, bh, arm: str, kl_beta: float, mse_scale: float, mask_pad: bool):
    v = vae.vae
    z, mu, logsigma = v.encoder(v.word_emb(bx.T).permute(1, 2, 0), v.g_pre_net(bg), bh)
    raw = v.decoder(z)
    zp = v.prior_flow(z, bg)
    logq = torch.distributions.Normal(mu, logsigma.exp()).log_prob(z)
    logp = v.prior_dist.log_prob(zp)
    density = (logq - logp).sum()
    denom = float(bx.numel())
    if mask_pad:
        nonpad = (bx != PAD)
        np_denom = float(nonpad.sum().clamp(min=1))
        if arm == "CE21":
            rec = F.cross_entropy(raw, bx, reduction="none").masked_select(nonpad).sum() / np_denom
        else:
            oh = F.one_hot(bx, num_classes=21).permute(0, 2, 1).to(raw)
            rec = mse_scale * (raw - oh).square().sum(dim=1).masked_select(nonpad).sum() / np_denom
    else:
        if arm == "CE21":
            rec = F.cross_entropy(raw, bx, reduction="sum") / denom
        else:
            oh = F.one_hot(bx, num_classes=21).permute(0, 2, 1).to(raw)
            rec = mse_scale * (raw - oh).square().sum() / denom
    kl_raw = density / denom
    return rec + kl_beta * kl_raw, rec, kl_raw


def run_vae_stage_cpu(job: dict) -> dict:
    """CPU worker: trains VAE (with val-split checkpointing for expanded), computes recon & prior_gen,
    and returns encoded train/val posteriors + decoder weights if run_ddpm is True."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "github_repo/model/source/corrected_code/AMP_VAEflow"))
    import metrics_suite as ms
    from modules.vae import VAEModel

    t0 = time.time()
    job_id = job["job_id"]
    cohort = job["cohort"]  # "pilot", "expanded_val_only", or "expanded"
    arm = job["arm"]
    seed = int(job["seed"])
    kl_beta = float(job["kl_beta"])
    mse_scale = float(job.get("mse_scale", 0.5))
    lr = float(job.get("lr", 5e-4))
    mask_pad = bool(job.get("mask_pad", False))
    vae_updates = int(job.get("vae_updates", 300))
    run_ddpm = bool(job.get("run_ddpm", False))
    val_select = bool(job.get("val_select", False))
    prior_compute_nn = bool(job.get("prior_compute_nn", False))

    if cohort == "pilot":
        tr_s, tr_r, tr_g, tr_l, tr_t = load_descriptor_dataset(
            ROOT / "github_repo/data/train_dev/train_descriptors.csv",
            ROOT / "github_repo/data/train_dev/train_cohort.csv",
        )
        ev_s, ev_r, ev_g, ev_l, ev_t = load_descriptor_dataset(
            ROOT / "github_repo/data/train_dev/dev_descriptors.csv",
            ROOT / "github_repo/data/train_dev/dev_cohort.csv",
        )
        va_pack = None
    else:
        tr_s, tr_r, tr_g, tr_l, tr_t = load_descriptor_dataset(
            ROOT / "revision_data/dbaasp_expanded/train_descriptors.csv",
            ROOT / "revision_data/dbaasp_expanded/train_cohort.csv",
        )
        va_s, va_r, va_g, va_l, va_t = load_descriptor_dataset(
            ROOT / "revision_data/dbaasp_expanded/val_descriptors.csv",
            ROOT / "revision_data/dbaasp_expanded/val_cohort.csv",
        )
        if cohort == "expanded_val_only":
            ev_s, ev_r, ev_g, ev_l, ev_t = va_s, va_r, va_g, va_l, va_t
        else:
            ev_s, ev_r, ev_g, ev_l, ev_t = load_descriptor_dataset(
                ROOT / "revision_data/dbaasp_expanded/test_descriptors.csv",
                ROOT / "revision_data/dbaasp_expanded/test_cohort.csv",
            )
        va_pack = (va_s, va_r, va_g, va_l, va_t)

    scaler = fit_scaler(tr_r, tr_g)
    tr_x, tr_g_t, tr_h_t, tr_lbl = tensorize(tr_s, tr_r, tr_g, tr_l, scaler)
    ev_x, ev_g_t, ev_h_t, ev_lbl = tensorize(ev_s, ev_r, ev_g, ev_l, scaler)
    if va_pack is not None:
        va_x, va_g_t, va_h_t, va_lbl = tensorize(va_pack[0], va_pack[1], va_pack[2], va_pack[3], scaler)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    vae = VAEModel(out_dim=21, con_dim=3, latent_size=16, sqz_prior=False, cond_drop=False, use_prior_flow=True, device="cpu")
    opt = torch.optim.Adam(vae.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    rng_idx = np.random.default_rng(seed)

    warmup = min(200, vae_updates // 2)
    eval_every = 50 if vae_updates <= 300 else 100
    best_val_elbo = float("inf")
    best_vae_step = vae_updates
    best_vae_state = None
    final_val_elbo = None
    final_val_kl = None

    def eval_val_loss():
        vae.eval()
        tot_loss, tot_kl, n_batches = 0.0, 0.0, 0
        with torch.no_grad():
            for s_i in range(0, len(va_x), 64):
                bx, bg, bh = va_x[s_i:s_i+64], va_g_t[s_i:s_i+64], va_h_t[s_i:s_i+64]
                v = vae.vae
                _, mu, ls = v.encoder(v.word_emb(bx.T).permute(1, 2, 0), v.g_pre_net(bg), bh)
                raw = v.decoder(mu)
                zp = v.prior_flow(mu, bg)
                logq = torch.distributions.Normal(mu, ls.exp()).log_prob(mu)
                logp = v.prior_dist.log_prob(zp)
                denom = float(bx.numel())
                if arm == "CE21":
                    rec = F.cross_entropy(raw, bx, reduction="sum") / denom
                else:
                    oh = F.one_hot(bx, num_classes=21).permute(0, 2, 1).to(raw)
                    rec = mse_scale * (raw - oh).square().sum() / denom
                kl_v = (logq - logp).sum() / denom
                tot_loss += float(rec + kl_beta * kl_v)
                tot_kl += float(kl_v)
                n_batches += 1
        vae.train()
        return tot_loss / max(1, n_batches), tot_kl / max(1, n_batches)

    vae.train()
    for step in range(1, vae_updates + 1):
        cur_lr = max(1e-7, lr * min(1.0, step / float(warmup)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        idx = rng_idx.integers(0, len(tr_x), size=32)
        bx, bg, bh = tr_x[idx], tr_g_t[idx], tr_h_t[idx]
        opt.zero_grad()
        loss, _, _ = _vae_loss(vae, bx, bg, bh, arm, kl_beta, mse_scale, mask_pad)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
        opt.step()

        if val_select and va_pack is not None and (step % eval_every == 0 or step == vae_updates):
            vl, vkl = eval_val_loss()
            final_val_elbo, final_val_kl = vl, vkl
            if vl < best_val_elbo:
                best_val_elbo = vl
                best_vae_step = step
                best_vae_state = {k: v.detach().cpu().clone() for k, v in vae.state_dict().items()}

    if val_select and best_vae_state is not None:
        vae.load_state_dict(best_vae_state)

    vae.eval()
    pred_seqs = []
    oracle_correct = 0
    oracle_tot = sum(len(s) for s in ev_s)
    oracle_aa_tot = collections.Counter()
    oracle_aa_ok = collections.Counter()
    with torch.no_grad():
        for s_i in range(0, len(ev_x), 64):
            bx, bg, bh = ev_x[s_i:s_i+64], ev_g_t[s_i:s_i+64], ev_h_t[s_i:s_i+64]
            v = vae.vae
            _, mu, _ = v.encoder(v.word_emb(bx.T).permute(1, 2, 0), v.g_pre_net(bg), bh)
            raw = v.decoder(mu)
            pred_seqs.extend(joint_decode_bkt(raw))
            aa_arg = raw[:, :20, :].argmax(dim=1).tolist()
            for bi, row in enumerate(aa_arg):
                tseq = ev_s[s_i + bi]
                for pos, ch in enumerate(tseq):
                    oracle_aa_tot[ch] += 1
                    if ALPHABET[row[pos]] == ch:
                        oracle_correct += 1
                        oracle_aa_ok[ch] += 1
    recon_res = eval_recon(pred_seqs, ev_s)
    sup = [c for c in ALPHABET if oracle_aa_tot[c] > 0]
    recon_res["oracle_len_micro_pct"] = 100.0 * oracle_correct / oracle_tot
    recon_res["oracle_len_macro_pct"] = 100.0 * sum(oracle_aa_ok[c] / oracle_aa_tot[c] for c in sup) / len(sup)

    tr_by_term = {"FREE": [s for s, t in zip(tr_s, tr_t) if t == "FREE"], "AMD": [s for s, t in zip(tr_s, tr_t) if t == "AMD"]}
    ev_by_term = {"FREE": [s for s, t in zip(ev_s, ev_t) if t == "FREE"], "AMD": [s for s, t in zip(ev_s, ev_t) if t == "AMD"]}

    prior_gen = {}
    with torch.no_grad():
        for tidx, tname in ((0, "FREE"), (1, "AMD")):
            g_rng = torch.Generator().manual_seed(seed * 10 + tidx + 400)
            z = torch.randn((N_GEN, 16, 48), generator=g_rng)
            raw = vae.vae.decoder(z)
            seqs = [s for s in joint_decode_bkt(raw) if s]
            prior_gen[tname] = ms.compute_all_generation_metrics(
                seqs, ev_by_term[tname], tr_by_term[tname], terminal=tname, compute_nn=prior_compute_nn, nn_max_eval=128
            )

    vae_elapsed = round(time.time() - t0, 1)
    per_aa_keep = recon_res.pop("per_aa")

    payload = None
    if run_ddpm:
        # Encode train and val posteriors on CPU for MPS DDPM stage
        def encode_all(xs, gs, hs):
            mus, lss = [], []
            with torch.no_grad():
                for s_i in range(0, len(xs), 64):
                    bx, bg, bh = xs[s_i:s_i+64], gs[s_i:s_i+64], hs[s_i:s_i+64]
                    v = vae.vae
                    _, mu, ls = v.encoder(v.word_emb(bx.T).permute(1, 2, 0), v.g_pre_net(bg), bh)
                    mus.append(mu)
                    lss.append(ls)
            return torch.stack([torch.cat(mus, dim=0), torch.cat(lss, dim=0)], dim=1)

        tr_post = encode_all(tr_x, tr_g_t, tr_h_t)
        va_post = encode_all(va_x, va_g_t, va_h_t) if va_pack is not None else None
        payload = {
            "tr_post": tr_post.numpy(),
            "tr_lbl": tr_lbl.numpy(),
            "va_post": va_post.numpy() if va_post is not None else None,
            "va_lbl": va_lbl.numpy() if va_pack is not None else None,
            "decoder_state": {k: v.cpu() for k, v in vae.vae.decoder.state_dict().items()},
            "tr_by_term": tr_by_term,
            "ev_by_term": ev_by_term,
        }

    summary = {
        "job": job,
        "vae_elapsed_s": vae_elapsed,
        "ddpm_elapsed_s": 0.0,
        "elapsed_s": vae_elapsed,
        "best_vae_step": best_vae_step if val_select else vae_updates,
        "best_val_elbo": round(best_val_elbo, 5) if (val_select and math.isfinite(best_val_elbo)) else None,
        "final_val_elbo": round(final_val_elbo, 5) if final_val_elbo is not None else None,
        "final_val_kl": round(final_val_kl, 5) if final_val_kl is not None else None,
        "best_ddpm_step": None,
        "best_val_ddpm_mse": None,
        "recon": recon_res,
        "per_aa": per_aa_keep,
        "prior_gen": prior_gen,
        "ddpm_gen": None,
    }
    if not run_ddpm:
        print(f"  [R2-S2 VAE {job_id:34s}] ({vae_elapsed:5.1f}s) best={summary['best_vae_step']} micro={recon_res['micro_pct']:5.2f}% macro={recon_res['macro_pct']:5.2f}% lMAE={recon_res['length_mae']:.2f} | PrF={prior_gen['FREE']['MMD2']:.4f}", flush=True)
    return {"summary": summary, "payload": payload}


def run_ddpm_stage_mps(summary: dict, payload: dict, device_str: str) -> Tuple[dict, dict]:
    """Single-threaded MPS DDPM trainer + sampler (256/terminal) returning decoded sequences for CPU metric scoring."""
    sys.path.insert(0, str(ROOT / "github_repo/model/source/corrected_code/AMP_VAEflow"))
    from modules.vae import VAEModel
    from modules.diff import UNet_conditional

    t0 = time.time()
    job = summary["job"]
    seed = int(job["seed"])
    ddpm_updates = int(job.get("ddpm_updates", 300))
    val_select = bool(job.get("val_select", False))

    dev = torch.device(device_str)
    tr_post = torch.from_numpy(payload["tr_post"]).to(dev)
    tr_lbl = torch.from_numpy(payload["tr_lbl"]).to(dev)
    va_post = torch.from_numpy(payload["va_post"]).to(dev) if payload["va_post"] is not None else None
    va_lbl = torch.from_numpy(payload["va_lbl"]).to(dev) if payload["va_lbl"] is not None else None

    torch.manual_seed(seed + 100)
    np.random.seed(seed + 100)
    unet = UNet_conditional(c_in=2, c_out=2, num_class1=2, num_class2=2).to(dev)
    opt_d = torch.optim.AdamW(unet.parameters(), lr=5e-3, eps=1e-5, betas=(0.9, 0.999), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt_d, max_lr=5e-3, total_steps=ddpm_updates)
    beta_sched = torch.linspace(1e-4, 0.02, 999, device=dev)
    alpha_hat = torch.cumprod(1.0 - beta_sched, dim=0)

    rng_d = np.random.default_rng(seed + 100)
    eval_every = 50 if ddpm_updates <= 300 else 100
    best_val_mse = float("inf")
    best_ddpm_step = ddpm_updates
    best_unet_state = None

    # Fixed validation noise probe (deterministic per seed) so val MSE is comparable across checkpoints
    if val_select and va_post is not None:
        v_gen = torch.Generator(device="cpu").manual_seed(seed + 999)
        va_t = torch.randint(1, 999, (len(va_post),), generator=v_gen).to(dev)
        va_eps = torch.randn(va_post.shape, generator=v_gen).to(dev)

    def eval_val_ddpm():
        unet.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for s_i in range(0, len(va_post), 32):
                x0 = va_post[s_i:s_i+32]
                y = va_lbl[s_i:s_i+32]
                tv = va_t[s_i:s_i+32]
                ev = va_eps[s_i:s_i+32]
                ah = alpha_hat[tv][:, None, None, None]
                xt = torch.sqrt(ah) * x0 + torch.sqrt(1.0 - ah) * ev
                pred = unet(xt, tv, y)
                tot += float(F.mse_loss(pred, ev, reduction="sum").item())
                cnt += ev.numel()
        unet.train()
        return tot / max(1, cnt)

    unet.train()
    for step in range(1, ddpm_updates + 1):
        idx = rng_d.integers(0, len(tr_post), size=8)
        x0 = tr_post[idx]
        y = tr_lbl[idx]
        drop_all = bool((rng_d.random(8) < 0.1).all())
        t_vals = torch.tensor(rng_d.integers(1, 999, size=8), dtype=torch.long, device=dev)
        ah = alpha_hat[t_vals][:, None, None, None]
        eps = torch.randn_like(x0)
        xt = torch.sqrt(ah) * x0 + torch.sqrt(1.0 - ah) * eps
        opt_d.zero_grad()
        pred = unet(xt, t_vals, None if drop_all else y)
        loss_d = F.mse_loss(pred, eps)
        loss_d.backward()
        opt_d.step()
        sched.step()

        if val_select and va_post is not None and (step % eval_every == 0 or step == ddpm_updates):
            vm = eval_val_ddpm()
            if vm < best_val_mse:
                best_val_mse = vm
                best_ddpm_step = step
                best_unet_state = {k: v.detach().cpu().clone() for k, v in unet.state_dict().items()}

    if val_select and best_unet_state is not None:
        unet.load_state_dict({k: v.to(dev) for k, v in best_unet_state.items()})

    # Sample 256 per terminal (4 batches x 64, 15 DDIM steps) on MPS, then decode on CPU VAE decoder
    unet.eval()
    vae_dec = VAEModel(out_dim=21, con_dim=3, latent_size=16, sqz_prior=False, cond_drop=False, use_prior_flow=True, device="cpu").vae.decoder
    vae_dec.load_state_dict(payload["decoder_state"])
    vae_dec.eval()

    steps_grid = np.linspace(998, 1, 15, dtype=int)
    decoded_by_term = {}
    for tidx, tname in ((0, "FREE"), (1, "AMD")):
        g_rng = torch.Generator(device="cpu").manual_seed(seed * 10 + tidx + 700)
        seqs = []
        for _ in range(4):  # 4 x 64 = 256 samples/terminal (matched to Suite 1!)
            B = 64
            x = torch.randn((B, 2, 16, 48), generator=g_rng).to(dev)
            y = torch.full((B,), tidx, dtype=torch.long, device=dev)
            with torch.no_grad():
                for idx_s in range(len(steps_grid)):
                    t_cur = int(steps_grid[idx_s])
                    t_prev = int(steps_grid[idx_s + 1]) if idx_s + 1 < len(steps_grid) else 0
                    t_tensor = torch.full((B,), t_cur, dtype=torch.long, device=dev)
                    eps_pred = unet(x, t_tensor, y)
                    ah_cur = alpha_hat[t_cur]
                    ah_prev = alpha_hat[t_prev] if t_prev > 0 else torch.tensor(1.0, device=dev)
                    x0_pred = (x - torch.sqrt(1.0 - ah_cur) * eps_pred) / torch.sqrt(ah_cur)
                    sigma = 0.5 * torch.sqrt((1.0 - ah_prev) / (1.0 - ah_cur) * (1.0 - ah_cur / ah_prev))
                    dir_xt = torch.sqrt(torch.clamp(1.0 - ah_prev - sigma ** 2, min=0.0)) * eps_pred
                    noise = torch.randn(x.shape, generator=g_rng).to(dev) if t_prev > 0 else torch.zeros_like(x)
                    x = torch.sqrt(ah_prev) * x0_pred + dir_xt + sigma * noise
                x_cpu = x.cpu()
                mu_lat = x_cpu[:, 0, :, :]
                logsig_lat = x_cpu[:, 1, :, :].clamp(-5.0, 2.0)
                z_samp = mu_lat + torch.exp(logsig_lat) * torch.randn(mu_lat.shape, generator=g_rng)
                raw = vae_dec(z_samp)
                seqs.extend([s for s in joint_decode_bkt(raw) if s])
        decoded_by_term[tname] = seqs

    if device_str == "mps":
        torch.mps.synchronize()
    ddpm_elapsed = round(time.time() - t0, 1)
    summary["ddpm_elapsed_s"] = ddpm_elapsed
    summary["elapsed_s"] = round(summary["vae_elapsed_s"] + ddpm_elapsed, 1)
    summary["best_ddpm_step"] = best_ddpm_step if val_select else ddpm_updates
    summary["best_val_ddpm_mse"] = round(best_val_mse, 5) if (val_select and math.isfinite(best_val_mse)) else None
    return summary, {"decoded_by_term": decoded_by_term, "tr_by_term": payload["tr_by_term"], "ev_by_term": payload["ev_by_term"]}


def score_ddpm_metrics_cpu(summary: dict, score_payload: dict, cache_path: str) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(ROOT / "scripts"))
    import metrics_suite as ms
    ddpm_gen = {}
    for tname in ("FREE", "AMD"):
        ddpm_gen[tname] = ms.compute_all_generation_metrics(
            score_payload["decoded_by_term"][tname],
            score_payload["ev_by_term"][tname],
            score_payload["tr_by_term"][tname],
            terminal=tname, compute_nn=True, nn_max_eval=128,
        )
    summary["ddpm_gen"] = ddpm_gen
    Path(cache_path).write_text(json.dumps(summary))
    j = summary["job"]
    print(f"  [R2-S2 FULL {j['job_id']:33s}] ({summary['elapsed_s']:5.1f}s) vae@{summary['best_vae_step']} ddpm@{summary['best_ddpm_step']} micro={summary['recon']['micro_pct']:5.2f}% | DDPM F={ddpm_gen['FREE']['MMD2']:.5f} A={ddpm_gen['AMD']['MMD2']:.5f} TriF={ddpm_gen['FREE']['Tri_JS']:.4f}", flush=True)
    return summary


def main():
    t_all = time.time()
    mps_dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[R2 Suite 2] Starting on CPU (7 VAE workers) + {mps_dev.upper()} (DDPM executor)...", flush=True)

    jobs = []
    # Block A: Expanded DBAASP Main 4 arms x 10 independent seeds (val-checkpointed on val n=223, 256 samples/terminal)
    for sd in SEEDS_10:
        jobs.append({"job_id": f"exp_CE21_b0.1_s{sd}", "group": "expanded_main_10seed", "cohort": "expanded",
                     "arm": "CE21", "seed": sd, "kl_beta": 0.1, "mse_scale": 0.5, "lr": 5e-4,
                     "vae_updates": 300, "run_ddpm": True, "ddpm_updates": 300, "val_select": True, "prior_compute_nn": False})
        jobs.append({"job_id": f"exp_MSE21_tuned_b0.1_s{sd}", "group": "expanded_main_10seed", "cohort": "expanded",
                     "arm": "MSE21", "seed": sd, "kl_beta": 0.1, "mse_scale": 10.5, "lr": 2e-3,
                     "vae_updates": 300, "run_ddpm": True, "ddpm_updates": 300, "val_select": True, "prior_compute_nn": False})
        jobs.append({"job_id": f"exp_CE21_b1.0_s{sd}", "group": "expanded_main_10seed", "cohort": "expanded",
                     "arm": "CE21", "seed": sd, "kl_beta": 1.0, "mse_scale": 0.5, "lr": 5e-4,
                     "vae_updates": 300, "run_ddpm": True, "ddpm_updates": 300, "val_select": True, "prior_compute_nn": False})
        jobs.append({"job_id": f"exp_MSE21_b1.0_s{sd}", "group": "expanded_main_10seed", "cohort": "expanded",
                     "arm": "MSE21", "seed": sd, "kl_beta": 1.0, "mse_scale": 0.5, "lr": 5e-4,
                     "vae_updates": 300, "run_ddpm": True, "ddpm_updates": 300, "val_select": True, "prior_compute_nn": False})

    # Block D: Compute-extended VAE-DDPM (1,000 VAE + 1,000 DDPM = 77.86 TFLOPs, 3 seeds, val-checkpointed)
    for sd in SEEDS_3:
        jobs.append({"job_id": f"exp_1000step_CE21_b0.1_s{sd}", "group": "expanded_budget_extended", "cohort": "expanded",
                     "arm": "CE21", "seed": sd, "kl_beta": 0.1, "mse_scale": 0.5, "lr": 5e-4,
                     "vae_updates": 1000, "run_ddpm": True, "ddpm_updates": 1000, "val_select": True, "prior_compute_nn": False})
        jobs.append({"job_id": f"exp_1000step_MSE21_tuned_b0.1_s{sd}", "group": "expanded_budget_extended", "cohort": "expanded",
                     "arm": "MSE21", "seed": sd, "kl_beta": 0.1, "mse_scale": 10.5, "lr": 2e-3,
                     "vae_updates": 1000, "run_ddpm": True, "ddpm_updates": 1000, "val_select": True, "prior_compute_nn": False})

    # Block B: Nested train(3,120) -> val(223) hyperparameter sweep (3 seeds x 9 configs; ZERO test access!)
    for sd in SEEDS_3:
        for beta in (0.01, 0.1, 1.0):
            jobs.append({"job_id": f"val_CE21_b{beta}_s{sd}", "group": "nested_val_sweep", "cohort": "expanded_val_only",
                         "arm": "CE21", "seed": sd, "kl_beta": beta, "mse_scale": 0.5, "lr": 5e-4,
                         "vae_updates": 300, "run_ddpm": False, "val_select": True, "prior_compute_nn": False})
            jobs.append({"job_id": f"val_MSE21_def_b{beta}_s{sd}", "group": "nested_val_sweep", "cohort": "expanded_val_only",
                         "arm": "MSE21", "seed": sd, "kl_beta": beta, "mse_scale": 0.5, "lr": 5e-4,
                         "vae_updates": 300, "run_ddpm": False, "val_select": True, "prior_compute_nn": False})
            jobs.append({"job_id": f"val_MSE21_tuned_b{beta}_s{sd}", "group": "nested_val_sweep", "cohort": "expanded_val_only",
                         "arm": "MSE21", "seed": sd, "kl_beta": beta, "mse_scale": 10.5, "lr": 2e-3,
                         "vae_updates": 300, "run_ddpm": False, "val_select": True, "prior_compute_nn": False})

    # Block C: Pilot 11 ablation rows x 10 seeds (reusing exact cached R1 seeds 222,333,444)
    for sd in SEEDS_10:
        for beta in (0.01, 0.1, 1.0):
            jobs.append({"job_id": f"pilot_CE21_b{beta}_s{sd}", "group": "pilot_kl_sweep_10seed", "cohort": "pilot",
                         "arm": "CE21", "seed": sd, "kl_beta": beta, "mse_scale": 0.5, "lr": 5e-4,
                         "vae_updates": 220, "run_ddpm": False, "val_select": False, "prior_compute_nn": False})
            jobs.append({"job_id": f"pilot_MSE21_b{beta}_s{sd}", "group": "pilot_kl_sweep_10seed", "cohort": "pilot",
                         "arm": "MSE21", "seed": sd, "kl_beta": beta, "mse_scale": 0.5, "lr": 5e-4,
                         "vae_updates": 220, "run_ddpm": False, "val_select": False, "prior_compute_nn": False})
            jobs.append({"job_id": f"pilot_MSE21_tuned_b{beta}_s{sd}", "group": "pilot_mse_tuned_10seed", "cohort": "pilot",
                         "arm": "MSE21", "seed": sd, "kl_beta": beta, "mse_scale": 10.5, "lr": 2e-3,
                         "vae_updates": 220, "run_ddpm": False, "val_select": False, "prior_compute_nn": False})
        jobs.append({"job_id": f"pilot_CE21_padmask_s{sd}", "group": "pilot_pad_ablation_10seed", "cohort": "pilot",
                     "arm": "CE21", "seed": sd, "kl_beta": 1.0, "mse_scale": 0.5, "lr": 5e-4, "mask_pad": True,
                     "vae_updates": 220, "run_ddpm": False, "val_select": False, "prior_compute_nn": False})
        jobs.append({"job_id": f"pilot_MSE21_padmask_s{sd}", "group": "pilot_pad_ablation_10seed", "cohort": "pilot",
                     "arm": "MSE21", "seed": sd, "kl_beta": 1.0, "mse_scale": 0.5, "lr": 5e-4, "mask_pad": True,
                     "vae_updates": 220, "run_ddpm": False, "val_select": False, "prior_compute_nn": False})

    r1_cache = OUT_DIR / "cache_suite2"
    r2_cache = OUT_DIR / "cache_r2_suite2"
    r2_cache.mkdir(exist_ok=True)

    results = []
    todo = []
    for j in jobs:
        r2p = r2_cache / f"{j['job_id']}.json"
        r1p = r1_cache / f"{j['job_id']}.json"
        if r2p.exists():
            results.append(json.loads(r2p.read_text()))
        elif j["cohort"] == "pilot" and r1p.exists():
            # Reuse exact R1 pilot seeds 222, 333, 444 (identical VAE code & 220 steps)
            d = json.loads(r1p.read_text())
            d["job"]["group"] = j["group"]
            r2p.write_text(json.dumps(d))
            results.append(d)
        else:
            todo.append((j, str(r2p)))

    print(f"[R2 Suite 2] Total={len(jobs)} | Reused/Cached={len(results)} | To run={len(todo)}", flush=True)

    # Interleave DDPM jobs first so MPS stays busy while CPU workers train VAEs!
    todo_ddpm = [x for x in todo if x[0]["run_ddpm"]]
    todo_vae_only = [x for x in todo if not x[0]["run_ddpm"]]
    ordered_todo = todo_ddpm + todo_vae_only

    score_futs = []
    with cf.ProcessPoolExecutor(max_workers=7) as cpu_ex:
        vae_futs = {cpu_ex.submit(run_vae_stage_cpu, j): (j, cpath) for j, cpath in ordered_todo}
        for f in cf.as_completed(vae_futs):
            j, cpath = vae_futs[f]
            res = f.result()
            summary, payload = res["summary"], res["payload"]
            if payload is None:
                Path(cpath).write_text(json.dumps(summary))
                results.append(summary)
            else:
                # Run DDPM on main process MPS immediately (CPU workers continue training remaining VAEs in parallel!)
                summary, spayload = run_ddpm_stage_mps(summary, payload, mps_dev)
                # Offload NW alignment / metric scoring back to CPU pool
                score_futs.append(cpu_ex.submit(score_ddpm_metrics_cpu, summary, spayload, cpath))
        for sf in cf.as_completed(score_futs):
            results.append(sf.result())

    results.sort(key=lambda r: r["job"]["job_id"])

    # AA support vs recall Spearman across 10 seeds of pilot CE21 b=1.0
    train_seqs = [r["sequence"] for r in csv.DictReader((ROOT / "github_repo/data/train_dev/train_cohort.csv").open())]
    tr_aa_cnt = collections.Counter(ch for s in train_seqs for ch in s)
    ce_pilot_runs = [r for r in results if r["job"]["cohort"] == "pilot" and r["job"]["arm"] == "CE21" and r["job"]["kl_beta"] == 1.0 and not r["job"].get("mask_pad", False)]
    aa_rec_summary = []
    for ch in ALPHABET:
        recs = [r["per_aa"][ch]["recall"] for r in ce_pilot_runs if r["per_aa"][ch]["recall"] is not None]
        if recs:
            aa_rec_summary.append({"aa": ch, "train_support": tr_aa_cnt[ch], "mean_dev_recall": float(np.mean(recs))})
    rho, pval = spearmanr([x["train_support"] for x in aa_rec_summary], [x["mean_dev_recall"] for x in aa_rec_summary])

    out = {
        "elapsed_seconds": round(time.time() - t_all, 1),
        "n_jobs": len(results),
        "seeds_10": SEEDS_10,
        "ddpm_device": mps_dev,
        "aa_support_vs_recall_spearman_10seed": {"rho": round(float(rho), 4), "p_value": float(pval), "per_aa": aa_rec_summary},
        "runs": results,
    }
    (OUT_DIR / "r2_suite2_10seed.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[R2 Suite 2 DONE] Total elapsed: {time.time()-t_all:.1f}s | n_jobs={len(results)} | AA Spearman rho={rho:.4f} (p={pval:.2e})", flush=True)


if __name__ == "__main__":
    main()
