# Phase 1 (Stage 1) Execution Instructions — NVIDIA L40S

Step-by-step instructions to run **Phase 1: Baseline Reproduction + Spectral Extraction** independently on an NVIDIA L40S (48 GB VRAM) over SSH.

> **Important:** Deploy/commit from `spectral_forgetting_fixed/spectral_forgetting/spectral-forgetting-nlp/` so all verified fixes (`eval_seed: 42`, pinned `datasets>=2.19.0,<3.0.0`, `env.json` environment dumps, and `scripts/run_stage1_l40s.sh`) are included.

---

## 1. What Stage 1 Runs

Stage 1 executes [scripts/run_phase1.py](../scripts/run_phase1.py) with:
- **Experiment config:** [configs/phase1_baseline.yaml](../configs/phase1_baseline.yaml)
- **Hardware profile:** [configs/compute/l40s_48gb.yaml](../configs/compute/l40s_48gb.yaml) (`bfloat16`, TF32, `batch_size=32`, `eval_batch_size=64`, `num_epochs=5`, `samples_per_task=5000`, `eval_samples_per_task=1000`, `gradient_checkpointing=false`)
- **Run matrix (36 runs total with `--include-bounds`):**
  - **Methods:** `zeroshot` (baseline for FWT), `oracle` (single-task upper bound), `seqft`, `olora`
  - **Benchmark:** `standard_cl_4task` (`ag_news`, `amazon`, `dbpedia`, `yahoo`)
  - **Orders:** `[0, 1, 2]`
  - **Seeds:** `[42, 123, 456]`

Phases 2, 3, and 4 are **not** run by this script and remain independent.

---

## 2. One-Time Setup on the L40S Machine

SSH into the L40S server, navigate to the repo root, and activate your Python environment (`conda` or `venv`, Python `>=3.9`):

```bash
cd /path/to/spectral-forgetting-nlp
# Example: conda activate continual_cl   (or source /path/to/venv/bin/activate)
```

*(Optional)* If your home directory has limited disk quota, point HuggingFace downloads (`google/t5-large` + datasets) to a scratch/storage drive before running:

```bash
export HF_HOME=/path/to/large_disk/hf_cache
```

*(Optional)* On a multi-GPU node, pin a specific L40S GPU:

```bash
export CUDA_VISIBLE_DEVICES=0
```

---

## 3. Running Stage 1 Safely Inside `tmux`

Always launch long GPU jobs inside `tmux` so an SSH disconnect or laptop sleep does **not** terminate the run.

### Step 1: Start a `tmux` session

```bash
tmux new -s stage1
```

Make sure your conda/venv is active inside the `tmux` shell (check with `which python`).

### Step 2: Run Stage 1

**Option A — Recommended two-step check (fast smoke check first, then full run):**

```bash
# 1. First-time run with dependency install + 4-run smoke check (order=0, seed=42)
bash scripts/run_stage1_l40s.sh --install --smoke

# 2. If smoke check succeeds, launch the full 36-run matrix
#    (--skip-existing automatically skips the 4 completed smoke runs!)
bash scripts/run_stage1_l40s.sh
```

**Option B — Single command for the entire Stage 1:**

```bash
# Pass --install only if dependencies are not yet installed in your environment
bash scripts/run_stage1_l40s.sh --install
```

If dependencies are already installed, omit `--install`:

```bash
bash scripts/run_stage1_l40s.sh
```

### Step 3: Detach and Monitor

- **Detach from `tmux` (keeps job running in background):** press `Ctrl+b`, release both keys, then press `d`.
- **List active sessions:**
  ```bash
  tmux ls
  ```
- **Reattach to view live console output:**
  ```bash
  tmux attach -t stage1
  ```
- **Scroll inside `tmux`:** press `Ctrl+b` then `[`, use arrow keys/`PgUp`/`PgDn`, and press `q` to exit scroll mode.
- **Monitor from another SSH shell without attaching:**
  ```bash
  nvidia-smi
  tail -f logs/stage1_l40s_*.log
  ```
- **Close `tmux` after completion:** run `exit` inside the attached session (or `tmux kill-session -t stage1`).

---

## 4. Script Flags & Resuming

[scripts/run_stage1_l40s.sh](../scripts/run_stage1_l40s.sh) automatically passes `--skip-existing` to `scripts/run_phase1.py`, so re-running the same command after any interruption resumes from the next unfinished `(method, order, seed)` run without redoing completed runs (any partial run directory without `final_results.json` will be re-run cleanly).

| Flag | Effect |
|---|---|
| `--smoke` | Runs only `order=0, seed=42` (`zeroshot`, `oracle`, `seqft`, `olora` = 4 runs) |
| `--install` | Runs `pip install -r requirements.txt` and `pip install -e . --no-deps` first |
| `--skip-tests` | Skips the pre-flight `pytest tests/ -v` check |
| `--no-bounds` | Runs only `seqft` + `olora` (18 runs), omitting `zeroshot` and `oracle` |
| `--benchmark NAME` | Overrides benchmark (e.g., `standard_cl_5task`) |
| `--device DEV` | Overrides `compute.device` (e.g., `cuda:0`, `cuda:1`) |
| `--output DIR` | Overrides output directory (default: `experiments/phase1_diagnostic`) |
| `-h`, `--help` | Prints usage summary |

### Direct Python Command (Without Wrapper Script)

If you prefer calling Python directly inside `tmux`:

```bash
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
pytest tests/ -v
python scripts/run_phase1.py \
  --config configs/phase1_baseline.yaml \
  --compute configs/compute/l40s_48gb.yaml \
  --include-bounds \
  --skip-existing
```

---

## 5. Expected Outputs & Post-Run Verification

All outputs are written under `experiments/phase1_diagnostic/` (and console logs under `logs/`):

```text
experiments/phase1_diagnostic/
├── all_results.json                        # Aggregated metrics across all completed runs
├── zeroshot_order{0,1,2}_seed{42,123,456}/
├── oracle_order{0,1,2}_seed{42,123,456}/
├── seqft_order{0,1,2}_seed{42,123,456}/
└── olora_order{0,1,2}_seed{42,123,456}/
    ├── final_results.json                  # Run AA, BWT, FWT, acc_matrix, task_list
    ├── acc_matrix.npy
    ├── cka_drift.json                      # (seqft & olora)
    ├── resolved_config.yaml                # Full merged config + L40S compute profile
    ├── env.json                            # Python/PyTorch/CUDA/GPU/pip freeze snapshot
    ├── checkpoints/                        # Per-task LoRA checkpoints
    ├── logs/
    ├── results/
    └── spectral_data/                      # (oracle, seqft, olora) Rank-8 thin QR+SVD .pt files
```

### Quick Sanity Checks After Stage 1 Finishes

1. **Count completed runs (expect 36 with `--include-bounds`):**
   ```bash
   ls experiments/phase1_diagnostic/*/final_results.json | wc -l
   ```
2. **Verify summary metrics in `all_results.json`:**
   - `olora` should substantially outperform `seqft` on `AA` and `BWT`.
   - `oracle` should show strong per-task diagonal accuracies (upper bound).
3. **Verify rank-8 SVD snapshots (not dense `1024` vectors):**
   ```bash
   python -c "import glob, torch; p = sorted(glob.glob('experiments/phase1_diagnostic/olora_order0_seed42/spectral_data/task_0_*/*.pt')); f = [x for x in p if not x.endswith('_AB.pt')][0]; d = torch.load(f, map_location='cpu', weights_only=False); print(f, d['S'].shape)"
   ```
   Expected `S` shape: `torch.Size([8])`.

---

## 6. Next Step (Separate / CPU-Only)

Once Stage 1 completes, **Phase 2** diagnostic analysis (tables, correlations, and plots) can be run independently on CPU whenever ready:

```bash
python scripts/run_phase2_analysis.py --config configs/phase2_analysis.yaml
```
