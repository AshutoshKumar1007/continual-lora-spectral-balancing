#!/usr/bin/env bash
# =============================================================================
# Phase 1 + Phase 2 Quick Diagnostic Check & Lightweight Bundle Script
#
# Runs on the L40S server (CPU-only, ~5 seconds) to:
#   1. Compute within-method (seqft vs olora) spectral/overlap correlations,
#      true oracle diagonal accuracies, CKA drift, and Stage 1 runtime.
#   2. Save the printout to experiments/phase2_analysis/within_method_check.txt
#   3. Package tiny diagnostic files (< ~200 KB) into phase1_check.tar.gz
#      (excluding multi-GB checkpoints and spectral_data).
#
# Usage:
#   bash scripts/check_phase1_phase2.sh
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

mkdir -p experiments/phase2_analysis
REPORT_TXT="experiments/phase2_analysis/within_method_check.txt"

"${PYTHON_BIN}" - <<'PY' | tee "${REPORT_TXT}"
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from scripts.run_phase2_analysis import load_spectral_data
from src.analysis.spectral import analyze_layer_spectrum, compute_pair_subspace_metrics
from src.analysis.forgetting import compute_pairwise_interference
from src.analysis.correlation import spectral_forgetting_correlation

p1_dir = Path("experiments/phase1_diagnostic")

# 1. Stage 1 timing from logs
log_files = sorted(Path("logs").glob("stage1_l40s_*.log")) if Path("logs").exists() else []
print("=== Stage 1 Log Timing ===")
if log_files:
    for lf in log_files:
        lines = [
            ln.strip() for ln in lf.read_text(errors="replace").splitlines()
            if ln.startswith("Started at") or ln.startswith("Finished at")
        ]
        print(f"  {lf.name}: {' | '.join(lines) if lines else 'no timestamps found'}")
else:
    print("  No logs/stage1_l40s_*.log found.")

# 2. Oracle true diagonal accuracies
oracle_diags = []
for rd in sorted(p1_dir.iterdir()):
    rf = rd / "final_results.json"
    if not rf.exists():
        continue
    res = json.loads(rf.read_text())
    if res["method"] == "oracle":
        oracle_diags.append(np.diag(np.array(res["acc_matrix"])))

print("\n=== Oracle True Diagonal Summary ===")
if oracle_diags:
    arr = np.vstack(oracle_diags)
    print(f"  n={len(oracle_diags)} runs | mean_diag={arr.mean():.4f} (std={arr.mean(axis=1).std():.4f})")
    print(f"  per-position mean: {[round(float(x), 4) for x in arr.mean(axis=0)]}")
else:
    print("  No oracle runs found.")

# 3. Within-method spectral/overlap correlations & CKA drift
for target_m in ("seqft", "olora"):
    px = {"sci": [], "overlap_V": [], "overlap_U": [], "top1_energy": [], "spectral_entropy": []}
    py = []
    cka_final = []
    for rd in sorted(p1_dir.iterdir()):
        rf = rd / "final_results.json"
        if not rf.exists():
            continue
        res = json.loads(rf.read_text())
        if res["method"] != target_m:
            continue
        sp = load_spectral_data(rd)
        tks = sorted(sp.keys())
        acc = np.array(res["acc_matrix"])
        for rec in compute_pairwise_interference(acc):
            tk_j, tk_t = tks[rec["victim_idx"]], tks[rec["inflictor_idx"]]
            specs = [analyze_layer_spectrum(v.get("delta_S", v["S"])) for v in sp[tk_t].values()]
            pms = [compute_pair_subspace_metrics(sp[tk_j][l], sp[tk_t][l]) for l in sp[tk_t] if l in sp[tk_j]]
            px["sci"].append(float(np.mean([s["sci"] for s in specs])))
            px["top1_energy"].append(float(np.mean([s["top1_energy"] for s in specs])))
            px["spectral_entropy"].append(float(np.mean([s["spectral_entropy"] for s in specs])))
            px["overlap_V"].append(float(np.mean([p["overlap_V"] for p in pms])))
            px["overlap_U"].append(float(np.mean([p["overlap_U"] for p in pms])))
            py.append(rec["forgetting"])
        cf = rd / "cka_drift.json"
        if cf.exists():
            last = json.loads(cf.read_text())[-1]["cka_similarity"]
            vals = [v for t, d in last.items() for v in d.values() if t != res["task_list"][-1]]
            if vals:
                cka_final.append(float(np.mean(vals)))

    print(f"\n=== {target_m} Within-Method (n={len(py)}) ===")
    if py:
        print(f"  forgetting: mean={np.mean(py):+.4f}, min={np.min(py):+.4f}, max={np.max(py):+.4f}")
    if cka_final:
        print(f"  mean final CKA similarity (prior tasks): {np.mean(cka_final):.4f} (std={np.std(cka_final):.4f})")
    if len(py) >= 3:
        for k, v in spectral_forgetting_correlation(px, py).items():
            print(f"  {k:16s}: rho={v['correlation']:+.3f}, p={v['p_value']:.4f}, sig={v['significant']}")
PY

# Package tiny selective files into phase1_check.tar.gz
FILE_LIST="$(mktemp)"
trap 'rm -f "${FILE_LIST}"' EXIT

{
    echo "${REPORT_TXT}"
    [[ -f "experiments/phase1_diagnostic/all_results.json" ]] && echo "experiments/phase1_diagnostic/all_results.json"
    find logs -maxdepth 1 -type f -name "stage1_l40s_*.log" 2>/dev/null || true
    find experiments/phase1_diagnostic -maxdepth 2 -type f -name "cka_drift.json" 2>/dev/null || true
    find experiments/phase1_diagnostic -maxdepth 2 -type f \( -name "resolved_config.yaml" -o -name "env.json" \) 2>/dev/null | head -n 2 || true
} | sort -u > "${FILE_LIST}"

tar -czf phase1_check.tar.gz -T "${FILE_LIST}"
echo ""
echo "Created lightweight archive:"
ls -lh phase1_check.tar.gz
