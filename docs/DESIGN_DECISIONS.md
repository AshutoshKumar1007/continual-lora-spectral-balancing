# Architecture & Research Design Decisions Log

This document records every key architectural, mathematical, and experimental design decision made during the audit and refinement of `spectral-forgetting-nlp`. Each entry follows an Architecture Decision Record (ADR) format so every experimental choice can be justified rigorously in reports or paper reviews.

---

## ADR-001: T5-large Precision Strategy on Kaggle T4 (`float32` Default)

- **Context:** `configs/base.yaml` originally specified `model.dtype: float16` and `training.fp16: true` for `google/t5-large` on an NVIDIA T4 (Turing architecture, 16 GB VRAM).
- **Problem:**
  1. `T5` models were pretrained in `bfloat16` (dynamic range $\approx 3.4 \times 10^{38}$). Under IEEE `float16` (max $\approx 6.55 \times 10^4$), internal attention/FFN activations overflow to `inf` $\rightarrow$ `NaN`.
  2. Loading the base model in `torch.float16` causes PEFT to initialize LoRA adapters in `float16`, triggering PyTorch `GradScaler` error: `ValueError: Attempting to unscale FP16 gradients`.
  3. T4 GPUs lack native `bfloat16` tensor-core acceleration.
- **Decision:** Set `model.dtype: "float32"`, `training.fp16: false`, and `model.gradient_checkpointing: true` in `configs/base.yaml`, while keeping automatic `bfloat16` support in `src/models/lora_model.py` (`_resolve_dtype`) for Ampere+ GPUs (L4/A100). If `float16` is ever explicitly requested, trainable LoRA adapters are cast to `float32`.
- **Consequence:** Numerically exact, NaN-free training on T4 with ~8–11 GB VRAM footprint (well inside 16 GB).
- **Files Affected:** `configs/base.yaml`, `src/models/lora_model.py`, `src/training/trainer.py`.

---

## ADR-002: True O-LoRA Implementation via Exact Merge-and-Reset (and Quantized Multi-Adapter Fallback)

- **Context:** The original `CLTrainer` maintained only a single `"default"` LoRA adapter across all tasks and added an orthogonality penalty $\|A_t A_j^T\|_F^2$ to those same weights.
- **Problem:** Penalizing the *only* active adapter to be orthogonal to Task 0's `A_0` forces the model to actively erase Task 0's weights during Task 1, making "O-LoRA" *worse* than naive sequential fine-tuning and violating Wang et al. (EMNLP 2023).
- **Decision:** Implement exact O-LoRA adapter semantics in `src/models/lora_utils.py` (`merge_and_reset_lora`) and `src/training/trainer.py`:
  - At the end of task $t$, snapshot $A_t$ on CPU inside `OrthoRegularizer` and save task $t$'s exact adapter SVD.
  - Before task $t+1$ (for standard `nn.Linear` layers): add $\frac{\alpha}{r} B_t A_t$ into the frozen base weight $W_{\text{eff}} \leftarrow W_{\text{eff}} + \frac{\alpha}{r} B_t A_t$, then re-initialize $(A_{t+1}, B_{t+1})$ fresh (Kaiming $A$, zero $B$).
  - For 4-bit/8-bit quantized models (QLoRA): automatically fall back to PEFT multi-adapter mode (`add_adapter` + `set_adapter(all_tasks)` + freezing prior adapters).
- **Mathematical Equivalence:** Since past adapters are frozen, $W_{\text{eff}} + \frac{\alpha}{r} B_t A_t = W_0 + \sum_{j=1}^{t-1} \frac{\alpha}{r} B_j^{\text{frozen}} A_j^{\text{frozen}} + \frac{\alpha}{r} B_t A_t$ identically, with $\mathcal{O}(1)$ runtime overhead regardless of $T$. Verified in `tests/test_orthogonal.py::test_merge_and_reset_lora_preserves_forward_exactly`.
- **Files Affected:** `src/models/lora_utils.py`, `src/training/orthogonal.py`, `src/training/trainer.py`.

---

## ADR-003: Exact Rank-$r$ Thin QR+SVD Instead of Full $(m \times n)$ SVD

- **Context:** `compute_svd()` and `spectral_balance()` originally formed $\Delta W = B A \in \mathbb{R}^{m \times n}$ ($1024 \times 1024$) and ran dense `torch.linalg.svd(delta_w, full_matrices=False)`.
- **Problem:**
  1. `spectral_balance()` inferred `r = len(S) = 1024` instead of LoRA rank `r = 8`, equalizing 1016 nullspace noise singular values and crashing `_set_lora_matrix` with `(1024, 1024)` vs `(1024, 8)`.
  2. Dense SVD created 1016 floating-point roundoff singular values ($\sim 10^{-7}$), inflating `SIR` to $\sim 10^7$ and bloating Phase 1 `.pt` snapshots to ~41 GB.
- **Decision:** Compute exact economy rank-$r$ SVD via reduced QR decompositions of $B \in \mathbb{R}^{m \times r}$ and $A^T \in \mathbb{R}^{n \times r}$, performing SVD only on the $r \times r$ core $R_B R_A^T$. Similarly compute per-task increments $\delta W_t = \Delta W_{\le t} - \Delta W_{< t}$ in SeqFT via stacked rank-$2r$ QR+SVD (`compute_diff_svd`). Do not persist dense `delta_w` matrices by default (reconstructible losslessly via $U \operatorname{diag}(S) V^T$).
- **Consequence:** >100× speedup and >100× disk savings (~250 MB across all Phase 1 runs instead of ~41 GB), zero roundoff tail artifacts, and exact separation of task increments $\delta W_t$ in SeqFT.
- **Files Affected:** `src/models/lora_utils.py`, `src/training/spectral_balance.py`.

---

## ADR-004: Differentiable Rényi-2 Spectral Concentration Regularizer (`spectral_reg`) vs Discrete SVD Equalization (`post_equalize`)

- **Context:** The original Phase 3 design relied solely on discrete post-step/post-epoch SVD equalization (`ΔW <- (||ΔW||_F / √r) U V^T`).
- **Problem:**
  1. Overwriting $(A, B)$ mid-training rotates the parameter basis while AdamW's first/second moments (`exp_avg`, `exp_avg_sq`) remain in the old basis.
  2. Applying equalization at `frequency="task"` after training finishes scales up near-zero tail singular directions without allowing the model to adapt, conflating optimizer disruption with spectral theory.
  3. Implementing a naive differentiable SVD penalty `torch.linalg.svdvals(B @ A)` inside the training loss causes `NaN` gradients whenever singular values are degenerate (including at step 0 where $B=0$!).
- **Decision:** Introduce `SpectralRegularizer` (`mode="spectral_reg"`) minimizing an **SVD-free, autograd-safe** excess Rényi-2 Spectral Concentration Index (SCI) computed on $r \times r$ Gram matrices $M = (B^T B)(A A^T)$:
  $$\mathcal{L}_{\text{spec}} = \lambda_{\text{spec}} \cdot \frac{1}{|L|} \sum_{l \in L} \frac{\operatorname{tr}(M_l^2) - \frac{1}{r}\operatorname{tr}(M_l)^2}{\operatorname{tr}(M_l)^2 + \epsilon^2}$$
  Retain `post_equalize` (now rank-$r$ correct, with optional `reset_optimizer_state=True` and `alpha_blend`) in a **2×3 factorial design** `{seqft, olora} × {none, spectral_reg, post_equalize}` so both smooth regularization and discrete equalization can be compared fairly.
- **Files Affected:** `src/training/spectral_balance.py`, `configs/phase3_intervention.yaml`, `scripts/run_phase3_intervention.py`.

---

## ADR-005: Eliminating Train/Eval Leakage, T5 Label Padding Bug, and Benchmark Registry Gaps

- **Context:** `src/data/benchmark.py` had four severe data bugs:
  1. Both `train_ds` and `eval_ds` loaded `split="train"` (100% overlap on small tasks like `cb`, severe leakage across GLUE).
  2. T5 `labels` used `pad_token_id` (`0`) instead of `-100`, wasting cross-entropy loss on padding tokens.
  3. `"boolq"` was listed in `configs/base.yaml` (`large_15task`) but missing from `TASK_REGISTRY`; `"yelp"` (from O-LoRA's 5-task Standard CL benchmark) was also absent.
  4. `trust_remote_code=True` failed under `datasets >= 4.0`.
- **Decision:**
  - Assign explicit held-out `eval_split` (`"test"` for AG News, Amazon, Yelp, DBpedia, Yahoo, IMDB; `"validation_matched"` for MNLI; `"validation"` for remaining GLUE/SuperGLUE tasks).
  - Add `"boolq"` and `"yelp"` (`yelp_polarity`) plus `standard_cl_5task` config tier alongside `standard_cl_4task` and `large_15task`.
  - Implement deterministic **stratified subsampling** (`stratified_indices`) so 14-class DBpedia and 10-class Yahoo remain class-balanced at `samples_per_task=2000`.
  - Mask label padding tokens to `-100` in `seq2seq`, add `causal` prompt/target masking for LLaMA-2, and map `-100` back to `pad_token_id` before `tokenizer.batch_decode()` in `_evaluate`.
- **Files Affected:** `src/data/benchmark.py`, `src/data/task_orders.py`, `configs/base.yaml`, `src/training/trainer.py`.

---

## ADR-006: Rank-Collapse Safe Spectral Metrics & Pairwise Interference Analysis

- **Context:** `compute_sir()` dropped zeros via `s = s[s > 0]` before checking `if len(s) < 2: return 1.0`, causing extreme rank-1 collapse (`[10, 0, 0, 0]`) to score `SIR = 1.0`. Furthermore, Phase 2 ran Spearman correlations on only `n = 4` points per run (where the final task always has `forgetting = 0.0`).
- **Decision:**
  - Fix `compute_sir()` to floor $\sigma_r$ at $10^{-8}$ and cap at $10^8$ without dropping zeros; elevate bounded metrics (`sci`, `spectral_entropy`, `effective_rank`, `top1_energy`) as primary diagnostics.
  - Pool **pairwise interference observations** $F_{j \to t} = a_{t-1,j} - a_{t,j}$ ($j < t$) across all runs, orderings, and seeds, correlating forgetting against both inflictor spectrum ($\text{SCI}_t, H_t$) and cross-task input/output subspace overlap ($V_j^T V_t$, $U_j^T U_t$, plus top-1 mode alignments).
  - Add lightweight held-out CKA representation drift probes (`_update_cka_drift` in `CLTrainer`) so weight-space spectral anomalies can be cross-checked against activation-space drift.
- **Files Affected:** `src/analysis/spectral.py`, `src/analysis/forgetting.py`, `src/analysis/correlation.py`, `src/utils/metrics.py`, `scripts/run_phase2_analysis.py`, `src/training/trainer.py`.

---

## ADR-007: Adding Zero-Shot and Independent Oracle Upper Bounds

- **Context:** `FWT` defaulted to `baseline_accs = 0` (inflating zero-shot baseline differences) and sequential methods could not distinguish **plasticity loss** (failing to learn task $t$ due to regularization) from **forgetting** (degradation after learning task $t$).
- **Decision:** Add `method="zeroshot"` (records $a_{0,j}^{\text{zs}}$) and `method="oracle"` (trains fresh independent LoRA per task from $W_0$ to measure $\text{oracle}_j$, yielding plasticity gap $\text{oracle}_j - a_{j,j}$) in `CLTrainer` and `scripts/run_phase1.py`.
- **Files Affected:** `src/training/trainer.py`, `src/utils/metrics.py`, `scripts/run_phase1.py`, `configs/phase1_baseline.yaml`.

---

## ADR-008: Unified Configuration Schema & Non-Mutating Runner Isolation

- **Context:** Multiple mismatches (`lora.rank` vs `lora.r`, `task_orders` vs `orderings`, `methods` list vs dict, `batch_size` vs `per_device_batch_size`, `ablation_frequency` vs `ablations.frequency`, `15_task` vs `large_15task`, `llama` vs `llama_extension`) caused crashes or silent hyperparameter ignores, and runner loops mutated shared `config` dicts across runs.
- **Decision:** Standardize every key in `configs/base.yaml` and phase YAMLs, resolve `task_orders` per benchmark tier via `resolve_task_orders()`, pass `target_layers` directly into `spectral_balance()`, and deep-copy `base_config` inside every `run_single()` call.
- **Files Affected:** `configs/*.yaml`, `src/data/task_orders.py`, `scripts/run_phase*.py`, `src/training/spectral_balance.py`.

---

## ADR-009: Hardware-Agnostic Execution via Compute Profile Overlays

- **Context:** Experiments may be executed across heterogeneous hardware — e.g., Kaggle/Colab T4 (16 GB VRAM, Turing `sm_75`, no fast `bfloat16`), remote SSH NVIDIA L40S (48 GB VRAM, Ada Lovelace `sm_89`, native `bfloat16` & TF32), or CPU debug environments.
- **Decision:** Keep all `src/` and `scripts/` code strictly independent of specific GPU specifications. Route `device`, `num_workers`, `pin_memory`, `allow_tf32`, `dtype`, `gradient_checkpointing`, `batch_size`, `eval_batch_size`, `num_epochs`, and sample counts exclusively through YAML config overlays in `configs/compute/` (`l40s_48gb.yaml`, `t4_16gb.yaml`, `cpu.yaml`) loaded via `--compute <overlay.yaml>` (plus optional `--device`).
- **Consequence:** Moving between T4 and L40S requires zero source changes; `l40s_48gb.yaml` enables native `bfloat16`, disables gradient checkpointing, uses `batch_size=32` / `eval_batch_size=64` / `num_epochs=5` / `samples_per_task=5000`, and automatically records the exact compute profile in `resolved_config.yaml`.
- **Files Affected:** `configs/compute/*.yaml`, `configs/base.yaml`, `src/utils/config.py`, `src/models/lora_model.py`, `src/training/trainer.py`, `scripts/run_phase{1,3,4}*.py`.
