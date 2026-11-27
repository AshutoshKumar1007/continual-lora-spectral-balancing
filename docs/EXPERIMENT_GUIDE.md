# Experiment Guide — Spectral Anatomy of Forgetting in NLP Continual LoRA

**Hardware-agnostic execution guide across L40S (SSH), T4 (Kaggle), or CPU.**

---

## Selecting a Compute Profile (`configs/compute/`)

All hardware/compute knobs (`device`, `dtype`, `gradient_checkpointing`, `batch_size`, `eval_batch_size`, `num_workers`, `allow_tf32`, sample/epoch scale) live strictly in YAML overlays under `configs/compute/` — **never in `src/`**:

- **NVIDIA L40S (48 GB VRAM via SSH — Recommended for full scale):**
  Pass `--compute configs/compute/l40s_48gb.yaml` (enables native `bfloat16`, TF32, `batch_size=32`, `eval_batch_size=64`, disables gradient checkpointing, and runs full `samples_per_task=5000`, `num_epochs=5`).
- **NVIDIA T4 (16 GB VRAM on Kaggle/Colab):**
  Pass `--compute configs/compute/t4_16gb.yaml` (uses `float32` + gradient checkpointing to prevent T5 `fp16` NaN crashes, `batch_size=8`, `samples_per_task=2000`, `num_epochs=3`).
- **CPU Debug:**
  Pass `--compute configs/compute/cpu.yaml`.

| Phase | Script / Notebook | Hardware | Output Directory |
|---|---|---|---|
| **0 (Smoke)** | `pytest tests/ -v` + 1-run sanity | Any GPU / CPU | `experiments/smoke_test` |
| **1 (Baselines + Spectra)** | `scripts/run_phase1.py` / `notebooks/01_phase1_train.ipynb` | GPU (`--compute ...`) | `experiments/phase1_diagnostic` |
| **2 (Diagnostics)** | `scripts/run_phase2_analysis.py` / `notebooks/02_phase2_analysis.ipynb` | CPU only | `experiments/phase2_analysis`, `results/figures/phase2`, `results/tables/phase2` |
| **3 (Intervention 2×3)** | `scripts/run_phase3_intervention.py` | GPU (`--compute ...`) | `experiments/phase3_intervention` |
| **4 (15-Task + Optional LLaMA)** | `scripts/run_phase4_extended.py` | GPU (`--compute ...`) | `experiments/phase4_extended` |

---

## Phase 0: Pre-Flight Verification (Do This First!)

Before committing multi-hour GPU runs, verify the environment and run a 1-order, 1-seed smoke test (replace `--compute` with `t4_16gb.yaml` if on T4):

```bash
pip install -r requirements.txt
pip install -e .
pytest tests/ -v

# Zero-shot + Oracle bounds (order 0, seed 42)
python scripts/run_phase1.py --compute configs/compute/l40s_48gb.yaml --method zeroshot --order 0 --seed 42
python scripts/run_phase1.py --compute configs/compute/l40s_48gb.yaml --method oracle --order 0 --seed 42

# Single SeqFT & O-LoRA sanity runs
python scripts/run_phase1.py --compute configs/compute/l40s_48gb.yaml --method seqft --order 0 --seed 42
python scripts/run_phase1.py --compute configs/compute/l40s_48gb.yaml --method olora --order 0 --seed 42
```

Verify:
- `oracle` achieves strong per-task diagonal accuracies without forgetting.
- `olora` substantially outperforms `seqft` on `AA` and `BWT`.
- Spectral `.pt` files contain rank-8 `S` vectors (not rank-1024).

---

## Phase 1: Baseline Reproduction + Spectral Extraction

```bash
# Full 2-method matrix (SeqFT, O-LoRA x 3 orders x 3 seeds = 18 runs)
python scripts/run_phase1.py --config configs/phase1_baseline.yaml

# Optional: include zeroshot + oracle bounds automatically
python scripts/run_phase1.py --config configs/phase1_baseline.yaml --include-bounds

# Optional: run O-LoRA's 5-task benchmark (adds Yelp)
python scripts/run_phase1.py --config configs/phase1_baseline.yaml --benchmark standard_cl_5task
```

Each run saves `final_results.json`, `acc_matrix.npy`, `cka_drift.json`, `resolved_config.yaml`, checkpoints, and rank-$r$ `spectral_data/task_k_<name>/*.pt`.

---

## Phase 2: Diagnostic Spectral & Interference Analysis (CPU)

```bash
python scripts/run_phase2_analysis.py --config configs/phase2_analysis.yaml
```

Produces:
- `experiments/phase2_analysis/phase2_analysis_summary.json` (method metrics, pooled pairwise Spearman correlations for `sci`, `spectral_entropy`, `overlap_V`, `overlap_U`, `top1_overlap_V`, OLS $R^2$, per-layer correlations, and canonical `top_vulnerable_layers`).
- `results/figures/phase2/` (`sci_heatmap_{seqft,olora}.pdf/png`, `forgetting_trajectory_{seqft,olora}.pdf/png`, `overlap_V_*.pdf/png`, `overlap_U_*.pdf/png`, `sv_dist_*.pdf/png`, `sci_vs_pairwise_forgetting.pdf/png`, `overlapV_vs_pairwise_forgetting.pdf/png`, `method_comparison_{aa,bwt}.pdf/png`).
- `results/tables/phase2/` (`method_comparison.tex`, `pairwise_correlations.csv`, `vulnerable_layers.csv`).

---

## Phase 3: Spectral Balancing Interventions

Tests the **2×3 factorial design** (`{seqft, olora}` × `{none, spectral_reg, post_equalize}`):

```bash
# Full 2x3 factorial
python scripts/run_phase3_intervention.py --config configs/phase3_intervention.yaml

# Single debug run with differentiable Rényi-2 spectral regularizer
python scripts/run_phase3_intervention.py --method olora --balance-mode spectral_reg --order 0 --seed 42

# Ablation 1: spectral regularization strength lambda_spec in {0.1, 0.5, 1.0, 2.0}
python scripts/run_phase3_intervention.py --ablation mechanism --method olora

# Ablation 2: discrete equalization frequency {step, 10_steps, 50_steps, epoch, task}
python scripts/run_phase3_intervention.py --ablation frequency --method olora

# Ablation 3: layer selection {all, top3_vulnerable, top5_vulnerable, early, late}
python scripts/run_phase3_intervention.py --ablation layer_selection --method olora --balance-mode spectral_reg
```

---

## Phase 4: Extended Validation (15-Task + Optional LLaMA-2-7B QLoRA)

```bash
# Automatically loads best Phase 3 config and evaluates on 15 tasks (large_15task)
python scripts/run_phase4_extended.py --config configs/phase4_extended.yaml

# Optional LLaMA-2-7B 4-bit QLoRA run (requires HF access & bitsandbytes)
python scripts/run_phase4_extended.py --config configs/phase4_extended.yaml --llama
```
