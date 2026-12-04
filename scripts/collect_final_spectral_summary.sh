#!/usr/bin/env bash
# =============================================================================
# Final Server Spectral Summary & Lightweight Bundle Collector (CPU-Only)
#
# Runs once on the L40S server (~20-30s, CPU-only, 0 GPU needed) to extract
# every remaining lightweight diagnostic artifact across Phase 1 + Phase 2 +
# Phase 3 WITHOUT copying multi-GB *.pt checkpoint/spectral tensor files:
#
#   1. Extracts exact per-task & cumulative SVD spectra (SCI, SIR, entropy,
#      r_eff, top1_energy, normalized singular spectrum) for all 68 CL runs
#      (18 Phase 1 seqft/olora + 36 Phase 3 main + 14 Phase 3 ablations),
#      plus late-decoder (block 16..23), top-5 vulnerable, and targeted subsets.
#   2. Computes cross-task subspace overlaps (U & V, delta & cumulative,
#      top-1 alignment, Grassmann distance) and within-cell Spearman correlations.
#   3. Computes 144-layer x 6-cell before/after vulnerability profiles.
#   4. Measures O-LoRA factor norms (||A||, ||B||) and actual |A_t A_j^T| overlap
#      directly from saved *_AB.pt snapshots.
#   5. Bundles all CSV/JSON/TXT summaries, per-epoch *.jsonl logs, configs/,
#      Phase 1/2/3 results/CKA JSONs, and stage logs into:
#        final_server_bundle.tar.gz  (< ~1 MB, strictly zero *.pt/*.bin files)
#
# Usage:
#   bash scripts/collect_final_spectral_summary.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" || -n "${CONDA_PREFIX:-}" ]] && command -v python >/dev/null 2>&1; then
        PYTHON_BIN="python"
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="python3"
    elif command -v python >/dev/null 2>&1; then
        PYTHON_BIN="python"
    else
        echo "[ERROR] Neither python3 nor python was found on PATH." >&2
        exit 1
    fi
fi

export PYTHONUNBUFFERED=1

OUT_SUM_DIR="experiments/final_server_summary"
mkdir -p "${OUT_SUM_DIR}"

"${PYTHON_BIN}" - <<'PY'
import csv
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from scripts.run_phase2_analysis import load_spectral_data
from src.analysis.correlation import spectral_forgetting_correlation
from src.analysis.forgetting import compute_pairwise_interference
from src.analysis.spectral import analyze_layer_spectrum, compute_pair_subspace_metrics
from src.models.lora_utils import _layer_matches

OUT_DIR = ROOT / "experiments" / "final_server_summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)

P1_DIR = ROOT / "experiments" / "phase1_diagnostic"
P2_DIR = ROOT / "experiments" / "phase2_analysis"
P3_DIR = ROOT / "experiments" / "phase3_intervention"

# Load top-5 vulnerable layers from Phase 2 summary if available
top5_vuln_layers = [
    "base_model.model.decoder.block.21.layer.0.SelfAttention.v",
    "base_model.model.decoder.block.20.layer.0.SelfAttention.v",
    "base_model.model.decoder.block.23.layer.0.SelfAttention.v",
    "base_model.model.decoder.block.17.layer.0.SelfAttention.v",
    "base_model.model.decoder.block.19.layer.0.SelfAttention.v",
]
p2_summary_path = P2_DIR / "phase2_analysis_summary.json"
if p2_summary_path.exists():
    try:
        p2_data = json.loads(p2_summary_path.read_text())
        vuln = [v["layer"] for v in p2_data.get("top_vulnerable_layers", [])[:5]]
        if vuln:
            top5_vuln_layers = vuln
    except Exception:
        pass

late_dec_substrings = [f"decoder.block.{i}." for i in range(16, 24)]

# Discover CL runs across Phase 1 + Phase 3 (main & ablations)
run_specs: list[tuple[str, Path]] = []
if P1_DIR.exists():
    for rd in sorted(P1_DIR.iterdir()):
        if rd.is_dir() and (rd / "final_results.json").exists():
            run_specs.append(("phase1", rd))

if P3_DIR.exists():
    for rd in sorted(P3_DIR.iterdir()):
        if rd.is_dir() and (rd / "final_results.json").exists():
            run_specs.append(("phase3_main", rd))
    for abl_name in ("ablation_mechanism", "ablation_frequency", "ablation_layers"):
        abl_dir = P3_DIR / abl_name
        if abl_dir.exists():
            for rd in sorted(abl_dir.iterdir()):
                if rd.is_dir() and (rd / "final_results.json").exists():
                    run_specs.append((abl_name, rd))

print(f"Discovered {len(run_specs)} completed run directories across Phase 1 & Phase 3.")

task_rows: list[dict] = []
pair_rows: list[dict] = []
ab_rows: list[dict] = []
sv_profiles: dict[str, dict[str, list[list[float]]]] = {}
layer_acc: dict[str, dict[str, dict[str, list[float]]]] = {}

def _cell_key(phase: str, res: dict) -> str:
    m = res.get("method", "unknown")
    bm = res.get("balance_mode", "none")
    if phase == "phase1":
        return f"{m}_none"
    if phase == "phase3_main":
        return f"{m}_{bm}"
    return f"{phase}__{res.get('run_name', '')}"

def _norm_sv_energy(s_arr: np.ndarray) -> np.ndarray:
    s = np.sort(np.abs(np.asarray(s_arr, dtype=float)))[::-1]
    s_sq = s ** 2
    tot = float(s_sq.sum())
    if tot < 1e-12 or len(s) == 0:
        return np.zeros_like(s)
    return s_sq / tot

def _load_ab_matrices(run_dir: Path) -> dict[str, dict[str, dict]]:
    sp_dir = run_dir / "spectral_data"
    out: dict[str, dict[str, dict]] = {}
    if not sp_dir.exists():
        return out
    for tdir in sorted(sp_dir.iterdir()):
        if not tdir.is_dir():
            continue
        tkey = tdir.name
        out[tkey] = {}
        for pt in sorted(tdir.glob("*_AB.pt")):
            payload = torch.load(pt, map_location="cpu", weights_only=False)
            lname = payload.get("layer_name", pt.stem.replace("_AB", ""))
            out[tkey][lname] = payload
    return out

for phase, rd in run_specs:
    res = json.loads((rd / "final_results.json").read_text())
    method = res.get("method", "unknown")
    if method == "zeroshot":
        continue

    run_name = res.get("run_name", rd.name)
    balance_mode = res.get("balance_mode", "none")
    balance_freq = res.get("balance_frequency")
    lambda_spec = res.get("lambda_spec")
    layer_tag = res.get("layer_tag", "all")
    target_layers = res.get("target_layers")
    order_idx = int(res.get("order_idx", -1))
    seed = int(res.get("seed", -1))
    task_list = res.get("task_list")
    ckey = _cell_key(phase, res)

    spectral = load_spectral_data(rd)
    if not spectral:
        print(f"  [WARN] No spectral_data in {rd}")
        continue

    task_keys = sorted(spectral.keys())
    if not task_list:
        task_list = [tk.split("_", 2)[-1] for tk in task_keys]

    # 1. Per-task spectral metrics + subset summaries + SV spectrum
    per_task_delta_specs: dict[str, dict[str, dict[str, float]]] = {}
    for ti, tk in enumerate(task_keys):
        layers = spectral[tk]
        if not layers:
            continue
        tname = task_list[ti] if ti < len(task_list) else tk.split("_", 2)[-1]
        per_task_delta_specs[tk] = {}

        all_delta, all_cum = [], []
        late_delta, top5_delta, targ_delta = [], [], []
        delta_p_vecs, cum_p_vecs = [], []

        for lname, svd in layers.items():
            s_cum = svd["S"]
            s_delta = svd.get("delta_S", s_cum)
            d_spec = analyze_layer_spectrum(s_delta)
            c_spec = analyze_layer_spectrum(s_cum)
            per_task_delta_specs[tk][lname] = d_spec

            all_delta.append(d_spec)
            all_cum.append(c_spec)

            p_d = _norm_sv_energy(s_delta.numpy() if isinstance(s_delta, torch.Tensor) else s_delta)
            p_c = _norm_sv_energy(s_cum.numpy() if isinstance(s_cum, torch.Tensor) else s_cum)
            if len(p_d) > 0:
                delta_p_vecs.append(p_d)
            if len(p_c) > 0:
                cum_p_vecs.append(p_c)

            if any(sub in lname for sub in late_dec_substrings):
                late_delta.append(d_spec)
            if lname in top5_vuln_layers:
                top5_delta.append(d_spec)
            if _layer_matches(lname, target_layers):
                targ_delta.append(d_spec)

            if phase in ("phase1", "phase3_main", "ablation_frequency", "ablation_layers", "ablation_mechanism"):
                l_bucket = layer_acc.setdefault(ckey, {}).setdefault(
                    lname, {"sci": [], "top1_energy": [], "effective_rank": [], "sir": [], "norm": [], "overlap_U": [], "overlap_V": []}
                )
                l_bucket["sci"].append(d_spec["sci"])
                l_bucket["top1_energy"].append(d_spec["top1_energy"])
                l_bucket["effective_rank"].append(d_spec["effective_rank"])
                l_bucket["sir"].append(d_spec["sir"])
                l_bucket["norm"].append(d_spec["norm"])

        def _mean_key(lst: list[dict], key: str) -> float:
            return float(np.mean([x[key] for x in lst])) if lst else float("nan")

        if delta_p_vecs:
            # Handle 2r increments in seqft (len up to 2r) vs r in olora separately by padding/truncating cleanly
            max_len_d = max(len(v) for v in delta_p_vecs)
            pad_d = [np.pad(v, (0, max_len_d - len(v))) for v in delta_p_vecs]
            sv_profiles.setdefault(ckey, {}).setdefault("delta", []).append(np.mean(pad_d, axis=0).tolist())
        if cum_p_vecs:
            max_len_c = max(len(v) for v in cum_p_vecs)
            pad_c = [np.pad(v, (0, max_len_c - len(v))) for v in cum_p_vecs]
            sv_profiles.setdefault(ckey, {}).setdefault("cum", []).append(np.mean(pad_c, axis=0).tolist())

        task_rows.append({
            "phase": phase,
            "cell": ckey,
            "run_name": run_name,
            "method": method,
            "balance_mode": balance_mode,
            "balance_frequency": balance_freq or "",
            "lambda_spec": "" if lambda_spec is None else lambda_spec,
            "layer_tag": layer_tag,
            "order_idx": order_idx,
            "seed": seed,
            "task_idx": ti,
            "task_name": tname,
            "n_layers": len(all_delta),
            "sci": _mean_key(all_delta, "sci"),
            "sir": _mean_key(all_delta, "sir"),
            "spectral_entropy": _mean_key(all_delta, "spectral_entropy"),
            "effective_rank": _mean_key(all_delta, "effective_rank"),
            "effective_rank_r2": _mean_key(all_delta, "effective_rank_r2"),
            "top1_energy": _mean_key(all_delta, "top1_energy"),
            "top2_energy": _mean_key(all_delta, "top2_energy"),
            "norm": _mean_key(all_delta, "norm"),
            "max_sv": _mean_key(all_delta, "max_sv"),
            "min_sv": _mean_key(all_delta, "min_sv"),
            "cum_sci": _mean_key(all_cum, "sci"),
            "cum_effective_rank": _mean_key(all_cum, "effective_rank"),
            "cum_top1_energy": _mean_key(all_cum, "top1_energy"),
            "cum_norm": _mean_key(all_cum, "norm"),
            "late_dec_sci": _mean_key(late_delta, "sci"),
            "late_dec_top1_energy": _mean_key(late_delta, "top1_energy"),
            "late_dec_effective_rank": _mean_key(late_delta, "effective_rank"),
            "top5_vuln_sci": _mean_key(top5_delta, "sci"),
            "top5_vuln_top1_energy": _mean_key(top5_delta, "top1_energy"),
            "top5_vuln_effective_rank": _mean_key(top5_delta, "effective_rank"),
            "targeted_sci": _mean_key(targ_delta, "sci"),
            "targeted_top1_energy": _mean_key(targ_delta, "top1_energy"),
            "targeted_effective_rank": _mean_key(targ_delta, "effective_rank"),
        })

    # 2. Pairwise subspace overlap & forgetting (CL methods only)
    acc = np.asarray(res["acc_matrix"], dtype=float)
    if method != "oracle" and len(task_keys) == acc.shape[0]:
        for rec in compute_pairwise_interference(acc):
            j, t = int(rec["victim_idx"]), int(rec["inflictor_idx"])
            tk_j, tk_t = task_keys[j], task_keys[t]
            lt = per_task_delta_specs.get(tk_t, {})
            if not lt:
                continue

            pms_d, pms_c, pms_top5 = [], [], []
            for lname in spectral[tk_t]:
                if lname in spectral[tk_j]:
                    pm_d = compute_pair_subspace_metrics(spectral[tk_j][lname], spectral[tk_t][lname], use_delta=True)
                    pm_c = compute_pair_subspace_metrics(spectral[tk_j][lname], spectral[tk_t][lname], use_delta=False)
                    pms_d.append(pm_d)
                    pms_c.append(pm_c)
                    if lname in top5_vuln_layers:
                        pms_top5.append(pm_d)
                    if phase in ("phase1", "phase3_main", "ablation_frequency", "ablation_layers", "ablation_mechanism"):
                        l_bucket = layer_acc.setdefault(ckey, {}).setdefault(
                            lname, {"sci": [], "top1_energy": [], "effective_rank": [], "sir": [], "norm": [], "overlap_U": [], "overlap_V": []}
                        )
                        l_bucket["overlap_U"].append(pm_d["overlap_U"])
                        l_bucket["overlap_V"].append(pm_d["overlap_V"])

            def _mk(lst, k):
                return float(np.mean([x[k] for x in lst])) if lst else float("nan")

            pair_rows.append({
                "phase": phase,
                "cell": ckey,
                "run_name": run_name,
                "method": method,
                "balance_mode": balance_mode,
                "balance_frequency": balance_freq or "",
                "lambda_spec": "" if lambda_spec is None else lambda_spec,
                "layer_tag": layer_tag,
                "order_idx": order_idx,
                "seed": seed,
                "victim_idx": j,
                "inflictor_idx": t,
                "victim_task": task_list[j] if j < len(task_list) else str(j),
                "inflictor_task": task_list[t] if t < len(task_list) else str(t),
                "forgetting": float(rec["forgetting"]),
                "acc_before": float(rec["acc_before"]),
                "acc_after": float(rec["acc_after"]),
                "inflictor_sci": float(np.mean([v["sci"] for v in lt.values()])),
                "inflictor_sir": float(np.mean([v["sir"] for v in lt.values()])),
                "inflictor_entropy": float(np.mean([v["spectral_entropy"] for v in lt.values()])),
                "inflictor_effective_rank": float(np.mean([v["effective_rank"] for v in lt.values()])),
                "inflictor_top1_energy": float(np.mean([v["top1_energy"] for v in lt.values()])),
                "overlap_U": _mk(pms_d, "overlap_U"),
                "overlap_V": _mk(pms_d, "overlap_V"),
                "top1_overlap_U": _mk(pms_d, "top1_overlap_U"),
                "top1_overlap_V": _mk(pms_d, "top1_overlap_V"),
                "grassmann_U": _mk(pms_d, "grassmann_U"),
                "grassmann_V": _mk(pms_d, "grassmann_V"),
                "cum_overlap_U": _mk(pms_c, "overlap_U"),
                "cum_overlap_V": _mk(pms_c, "overlap_V"),
                "top5_overlap_U": _mk(pms_top5, "overlap_U"),
                "top5_overlap_V": _mk(pms_top5, "overlap_V"),
            })

    # 3. Direct O-LoRA *_AB.pt factor geometry & |A_t A_j^T| check
    if method == "olora":
        ab_data = _load_ab_matrices(rd)
        ab_keys = sorted(ab_data.keys())
        if len(ab_keys) >= 2 and ab_data[ab_keys[0]]:
            a_norms, b_norms = [], []
            pair_l1_vals, last_task_l1_vals, pair_cos_vals = [], [], []
            union_eranks = []
            layers_ab = sorted(ab_data[ab_keys[0]].keys())
            for lname in layers_ab:
                As = []
                for tk in ab_keys:
                    if lname not in ab_data[tk]:
                        continue
                    A_t = ab_data[tk][lname]["A"].float()
                    B_t = ab_data[tk][lname]["B"].float()
                    a_norms.append(float(torch.linalg.norm(A_t)))
                    b_norms.append(float(torch.linalg.norm(B_t)))
                    As.append(A_t)
                for idx_t in range(1, len(As)):
                    for idx_j in range(idx_t):
                        prod = As[idx_t] @ As[idx_j].T
                        l1_val = float(torch.abs(prod).sum())
                        pair_l1_vals.append(l1_val)
                        if idx_t == len(As) - 1:
                            last_task_l1_vals.append(l1_val)
                        na = float(torch.linalg.norm(As[idx_t])) * float(torch.linalg.norm(As[idx_j]))
                        pair_cos_vals.append(float((prod * prod).sum()) / max(na * na, 1e-12))
                if len(As) >= 2:
                    all_A = torch.cat(As, dim=0)
                    _, s_u, _ = torch.linalg.svd(all_A, full_matrices=False)
                    union_eranks.append(analyze_layer_spectrum(s_u.numpy())["effective_rank"])

            ab_rows.append({
                "phase": phase,
                "cell": ckey,
                "run_name": run_name,
                "balance_mode": balance_mode,
                "balance_frequency": balance_freq or "",
                "lambda_spec": "" if lambda_spec is None else lambda_spec,
                "order_idx": order_idx,
                "seed": seed,
                "mean_A_norm": float(np.mean(a_norms)) if a_norms else float("nan"),
                "mean_B_norm": float(np.mean(b_norms)) if b_norms else float("nan"),
                "mean_pair_l1_AtAj": float(np.mean(pair_l1_vals)) if pair_l1_vals else float("nan"),
                "sum_pair_l1_last_task": float(sum(last_task_l1_vals)) if last_task_l1_vals else float("nan"),
                "mean_pair_cos_AtAj": float(np.mean(pair_cos_vals)) if pair_cos_vals else float("nan"),
                "mean_union_A_effective_rank": float(np.mean(union_eranks)) if union_eranks else float("nan"),
            })

def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

_write_csv(OUT_DIR / "phase1_phase3_task_spectra.csv", task_rows)
_write_csv(OUT_DIR / "phase1_phase3_pair_subspace.csv", pair_rows)
_write_csv(OUT_DIR / "olora_orthogonality_summary.csv", ab_rows)

layer_profile_rows = []
for ckey in sorted(layer_acc.keys()):
    for lname in sorted(layer_acc[ckey].keys()):
        b = layer_acc[ckey][lname]
        layer_profile_rows.append({
            "cell": ckey,
            "layer": lname,
            "mean_sci": float(np.mean(b["sci"])) if b["sci"] else float("nan"),
            "mean_top1_energy": float(np.mean(b["top1_energy"])) if b["top1_energy"] else float("nan"),
            "mean_effective_rank": float(np.mean(b["effective_rank"])) if b["effective_rank"] else float("nan"),
            "mean_sir": float(np.mean(b["sir"])) if b["sir"] else float("nan"),
            "mean_norm": float(np.mean(b["norm"])) if b["norm"] else float("nan"),
            "mean_overlap_U": float(np.mean(b["overlap_U"])) if b["overlap_U"] else float("nan"),
            "mean_overlap_V": float(np.mean(b["overlap_V"])) if b["overlap_V"] else float("nan"),
        })
_write_csv(OUT_DIR / "phase1_phase3_layer_profiles.csv", layer_profile_rows)

sv_summary = {}
for ckey, d in sv_profiles.items():
    sv_summary[ckey] = {}
    for kind, vecs in d.items():
        if not vecs:
            continue
        max_len = max(len(v) for v in vecs)
        padded = [np.pad(np.asarray(v, dtype=float), (0, max_len - len(v))) for v in vecs]
        sv_summary[ckey][kind] = np.mean(padded, axis=0).tolist()

# Cell-level statistical summary & correlations
cell_summary = {}
cells_order = [
    "oracle_none",
    "seqft_none", "seqft_spectral_reg", "seqft_post_equalize",
    "olora_none", "olora_spectral_reg", "olora_post_equalize",
]
extra_cells = sorted({r["cell"] for r in task_rows} - set(cells_order))
report_lines = []
report_lines.append("=== Phase 1 + Phase 3 Spectral & Subspace Summary ===")
report_lines.append(
    f"{'Cell':48s} | {'SCI':6s} | {'r_eff':6s} | {'Top1':6s} | {'LateSCI':7s} | {'Ov_U':6s} | {'Ov_V':6s} | {'||A||':6s} | {'|AtAj|':7s}"
)
report_lines.append("-" * 124)

for ckey in cells_order + extra_cells:
    tr = [r for r in task_rows if r["cell"] == ckey]
    pr = [r for r in pair_rows if r["cell"] == ckey]
    ar = [r for r in ab_rows if r["cell"] == ckey]
    if not tr:
        continue
    sci_m = float(np.mean([r["sci"] for r in tr]))
    reff_m = float(np.mean([r["effective_rank"] for r in tr]))
    top1_m = float(np.mean([r["top1_energy"] for r in tr]))
    late_m = float(np.mean([r["late_dec_sci"] for r in tr]))
    cum_sci_m = float(np.mean([r["cum_sci"] for r in tr]))
    ov_u = float(np.mean([r["overlap_U"] for r in pr])) if pr else float("nan")
    ov_v = float(np.mean([r["overlap_V"] for r in pr])) if pr else float("nan")
    anorm = float(np.mean([r["mean_A_norm"] for r in ar])) if ar else float("nan")
    ataj = float(np.mean([r["mean_pair_l1_AtAj"] for r in ar])) if ar else float("nan")

    corrs = {}
    if len(pr) >= 6:
        y_f = [r["forgetting"] for r in pr]
        px = {k: [r[k] for r in pr] for k in ("inflictor_sci", "overlap_U", "overlap_V", "top1_overlap_U", "top1_overlap_V")}
        corrs = spectral_forgetting_correlation(px, y_f, method="spearman")

    cell_summary[ckey] = {
        "n_task_obs": len(tr),
        "n_pair_obs": len(pr),
        "mean_sci": sci_m,
        "mean_cum_sci": cum_sci_m,
        "mean_effective_rank": reff_m,
        "mean_top1_energy": top1_m,
        "mean_late_dec_sci": late_m,
        "mean_overlap_U": ov_u,
        "mean_overlap_V": ov_v,
        "mean_A_norm": anorm,
        "mean_pair_l1_AtAj": ataj,
        "within_cell_spearman": corrs,
    }
    report_lines.append(
        f"{ckey:48s} | {sci_m:.4f} | {reff_m:.3f}  | {top1_m:.4f} | {late_m:.4f}  | {ov_u:.4f} | {ov_v:.4f} | {anorm:.3f}  | {ataj:.5f}"
    )

(OUT_DIR / "phase1_phase3_summary.json").write_text(
    json.dumps({"cells": cell_summary, "sv_energy_profiles": sv_summary, "top5_vulnerable_layers": top5_vuln_layers}, indent=2)
)
report_txt = "\n".join(report_lines) + "\n"
(OUT_DIR / "final_spectral_summary.txt").write_text(report_txt)
print("\n" + report_txt)

# Bundle all lightweight non-tensor artifacts across Phase 1 + Phase 2 + Phase 3 + configs
bundle_path = ROOT / "final_server_bundle.tar.gz"
FORBIDDEN_SUFFIXES = {".pt", ".pth", ".bin", ".safetensors", ".npy", ".ckpt"}

candidates: list[Path] = []
for p in sorted(OUT_DIR.rglob("*")):
    if p.is_file():
        candidates.append(p)

for pat_root, patterns in [
    (ROOT / "configs", ["**/*.yaml"]),
    (ROOT / "logs", ["stage1_l40s_*.log", "stage3_l40s_*.log"]),
    (P2_DIR, ["phase2_analysis_summary.json", "within_method_check.txt", "phase2_analysis.log"]),
    (ROOT / "results" / "tables" / "phase2", ["*.csv", "*.tex"]),
    (
        P1_DIR,
        [
            "all_results.json",
            "*/final_results.json",
            "*/cka_drift.json",
            "*/resolved_config.yaml",
            "*/env.json",
            "*/results/metrics_after_task_*.json",
            "*/logs/*.jsonl",
        ],
    ),
    (
        P3_DIR,
        [
            "phase3_all_results.json",
            "phase3*.log",
            "*/final_results.json",
            "*/cka_drift.json",
            "*/resolved_config.yaml",
            "*/env.json",
            "*/results/metrics_after_task_*.json",
            "*/logs/*.jsonl",
            "ablation_*/phase3_all_results.json",
            "ablation_*/phase3*.log",
            "ablation_*/*/final_results.json",
            "ablation_*/*/cka_drift.json",
            "ablation_*/*/resolved_config.yaml",
            "ablation_*/*/env.json",
            "ablation_*/*/results/metrics_after_task_*.json",
            "ablation_*/*/logs/*.jsonl",
        ],
    ),
]:
    if not pat_root.exists():
        continue
    for pat in patterns:
        candidates.extend(sorted(pat_root.glob(pat)))

seen: set[Path] = set()
with tarfile.open(bundle_path, "w:gz") as tar:
    for f in candidates:
        if not f.is_file():
            continue
        assert f.suffix.lower() not in FORBIDDEN_SUFFIXES, f"Refusing binary tensor file: {f}"
        if f in seen:
            continue
        seen.add(f)
        tar.add(f, arcname=str(f.relative_to(ROOT)))

size_kb = bundle_path.stat().st_size / 1024.0
print(f"Created lightweight final archive: {bundle_path.name} ({len(seen)} files, {size_kb:.1f} KB, 0 tensor files)")
PY
