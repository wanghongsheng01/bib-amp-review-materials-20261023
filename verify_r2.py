#!/usr/bin/env python3
"""Offline verifier for BIB-26-2683 Second Revision (v9-revision-r2-2026-12-30); stdlib only."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

R = Path(__file__).resolve().parent


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


# 1. Run full v7 + v8 (R1) integrity & benchmark verification
r1 = subprocess.run([sys.executable, str(R / "verify_r1.py")], cwd=R, check=True, text=True, capture_output=True)
r1_res = json.loads(r1.stdout)
assert r1_res["status"] == "PASS"

# 2. Verify R2 frozen results & invariants
ms = json.loads((R / "revision_r2/results/r2_master_summary.json").read_text(encoding="utf-8"))
s1 = json.loads((R / "revision_r2/results/r2_suite1_10seed.json").read_text(encoding="utf-8"))
s2 = json.loads((R / "revision_r2/results/r2_suite2_10seed.json").read_text(encoding="utf-8"))
wl = json.loads((R / "revision_r2/results/r2_wetlab_deep_audit.json").read_text(encoding="utf-8"))

# Suite 1: 10 matched independent seeds x 8 models x 2 cohorts x 2 termini = 320 runs (160 model-seed runs)
assert s1["n_seeds"] == 10 and len(s1["seeds"]) == 10 and s1["samples_per_terminal"] == 256
s1_run_count = 0
for coh in ("pilot", "expanded"):
    models = s1[coh]["models"]
    assert len(models) == 8
    for m_name, m_obj in models.items():
        for term in ("FREE", "AMD"):
            assert len(m_obj["runs"][term]) == 10, f"Expected 10 seeds for {coh}/{m_name}/{term}"
        s1_run_count += len(m_obj["runs"]["FREE"])
assert s1_run_count == 160
pca = ms["suite1_metric_correlation"]
assert pca["n_points"] == 320
assert abs(pca["pca_cumvar_pc1_pc2"] * 100.0 - 96.02) < 0.05
assert abs(pca["participation_ratio_effective_dim"] - 1.514) < 0.01

# Suite 2: 183 runs across 6 groups (nested val sweep strictly val-only, zero test access)
assert len(s2["runs"]) == 183, f"Expected 183 Suite 2 runs, got {len(s2['runs'])}"
s2_groups = {}
for run in s2["runs"]:
    g = run["job"]["group"]
    s2_groups[g] = s2_groups.get(g, 0) + 1
    if g == "nested_val_sweep":
        assert run["job"]["cohort"] == "expanded_val_only"
assert s2_groups == {
    "expanded_main_10seed": 40,
    "nested_val_sweep": 27,
    "pilot_kl_sweep_10seed": 60,
    "pilot_mse_tuned_10seed": 30,
    "pilot_pad_ablation_10seed": 20,
    "expanded_budget_extended": 6,
}, f"Unexpected Suite 2 group counts: {s2_groups}"

# Exact 1,024-permutation Holm/BH tests
f1 = ms["paired_statistical_tests"]["family1_reconstruction"]
f2 = ms["paired_statistical_tests"]["family2_generation"]
assert len(f1) == 6 and len(f2) == 10
for row in f1 + f2:
    assert row["n_seeds"] == 10
    assert row["n_permutations"] == 1024
for row in f2:
    assert abs(row["p_perm_raw"] - 2 / 1024) < 1e-9
    assert abs(row["p_perm_holm"] - 20 / 1024) < 1e-9
    assert abs(row["q_perm_bh"] - 2 / 1024) < 1e-9

# Exact FlopCounterMode FLOPs ledger
ledger = ms["compute_budget_ledger"]
tf_by_name = {row["model"]: round(row["total_tflops"], 2) for row in ledger}
assert tf_by_name["LSTM-small"] == 0.45
assert tf_by_name["LSTM-matched"] == 9.82
assert tf_by_name["Transformer-LM"] == 13.62
assert tf_by_name["GRU-VAE (CE21 / MSE21)"] == 10.46
assert tf_by_name["VAE-DDPM (standard: 300+300)"] == 23.36
assert tf_by_name["VAE-DDPM (extended: 1000+1000)"] == 77.86

# Wet-lab 6-rule & discordant-cell forensic audit
rules = wl["od600_threshold_sensitivity"]
assert len(rules) == 6
assert rules[1]["concordance_of_108"] == 105
assert rules[1]["saureus_le_31_25"] == 6
disc_010 = wl["three_discordant_cells_od010"]
assert len(disc_010) == 3
disc_pairs = {(d["sample_id"], d["strain"]) for d in disc_010}
assert disc_pairs == {
    ("pp1-1", "S. aureus ATCC 29213"),
    ("pp1-1", "E. faecalis ATCC 29212"),
    ("pp3-14", "P. aeruginosa ATCC 27853"),
}
anom = wl["replicate_and_control_audit"]["anomalous_blanks_gt_008"]
assert len(anom) == 1 and anom[0]["sample_id"] == "pp1-1" and abs(anom[0]["blank_od600"] - 0.3062) < 1e-6

# Zero-drift manuscript verification against r2_master_summary.json
main_clean = (R / "revision_r2/manuscript/main_clean.tex").read_text(encoding="utf-8")
supp = (R / "revision_r2/manuscript/supplement_revised.tex").read_text(encoding="utf-8")
assert len(re.findall(r"\\textbf\{Alt text:\}", main_clean)) == 5
for tok in [
    "94.38", "94.39", "99.99", "0.00330", "0.00351", "0.04036", "0.06203",
    "0.02937", "0.01503", "36.9", "0.00195", "0.0195", "1,024", "23.36",
    "77.86", "105/108", "pp3-14", "0.3062", "v9-revision-r2-2026-12-30",
]:
    assert tok in main_clean, f"Missing '{tok}' in main_clean.tex"
for tok in ["0.00195", "0.0195", "1,024", "23.36", "77.86", "0.3062", "95.09", "94.76", "v9-revision-r2-2026-12-30"]:
    assert tok in supp, f"Missing '{tok}' in supplement_revised.tex"

# Verify VERSION.json R2 document SHA-256 digests
ver = json.loads((R / "VERSION.json").read_text(encoding="utf-8"))
assert ver["version"] == "v9-revision-r2-2026-12-30"
for rel, expected in ver["r2_document_sha256"].items():
    actual = sha256(R / rel)
    assert actual == expected, f"R2 SHA-256 mismatch for {rel}: {actual} != {expected}"

out = {
    "release": "v9-revision-r2-2026-12-30",
    "r1_and_v7_baseline": r1_res,
    "r2_suite1_runs": s1_run_count,
    "r2_suite2_runs": len(s2["runs"]),
    "r2_suite2_groups": s2_groups,
    "r2_exact_permutations_per_test": 1024,
    "r2_family1_tests": len(f1),
    "r2_family2_tests": len(f2),
    "r2_tflops_ledger": tf_by_name,
    "r2_od600_primary_discordant_cells": len(disc_010),
    "r2_documents_sha256_verified": len(ver["r2_document_sha256"]),
    "status": "PASS",
}
print(json.dumps(out, indent=2))
