# Architecture & Code Reference

**Developer reference for `spectral-forgetting-nlp` (updated and verified Nov 2026).**

See also:
- [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md) — Engineering & research decisions log (ADR-001 to ADR-008)
- [EXPERIMENT_MATHEMATICS.md](EXPERIMENT_MATHEMATICS.md) — Exact equations for SVD, SCI regularizer, O-LoRA, and metrics

---

## Module Map

```
src/
├── utils/           Config inheritance, logging, seeding, CL & pairwise metrics
├── data/            Task registry (16 NLP tasks, disjoint train/eval splits), task orderings
├── models/          T5 + LoRA, LLaMA-2 + QLoRA, thin QR+SVD, rank-r balance, merge-and-reset
├── training/        CLTrainer (zeroshot, oracle, seqft, olora), OrthoRegularizer, SpectralRegularizer, CKA probes
└── analysis/        Spectral metrics (SCI, SIR, H, r_eff, overlaps), pairwise forgetting, CKA, plots
```

### Dependency Flow

```
utils ← data ← models ← training
  ↑                        ↑
  └────── analysis ────────┘
```

All `src/analysis/` modules run CPU-only with NumPy/SciPy/Matplotlib (PyTorch is optional).

---

## Key Components

### `src/utils/`
- `config.py`: Resolves `defaults: [base]` YAML inheritance with recursive deep-merge.
- `seed.py`: Deterministic seeding with `torch.use_deterministic_algorithms(True, warn_only=True)` for CUDA safety.
- `metrics.py`: `compute_cl_metrics(acc_matrix, baseline_accs, oracle_accs)`, `compute_pairwise_forgetting(acc_matrix)`, `average_accuracy_at_step`.
- `logging.py`: Structured file/console logger and append-only `MetricLogger` (`.jsonl`).

### `src/data/`
- `benchmark.py`:
  - `TASK_REGISTRY`: 16 tasks (`ag_news`, `amazon`, `yelp`, `dbpedia`, `yahoo`, `sst2`, `mnli`, `qnli`, `qqp`, `mrpc`, `cola`, `rte`, `boolq`, `cb`, `wic`, `imdb`) with strictly disjoint `split="train"` and `eval_split` (`"test"`, `"validation"`, or `"validation_matched"`).
  - `stratified_indices`: Class-balanced subsampling for multi-class benchmarks.
  - `load_task_dataset`: Masks label padding as `-100` for `seq2seq` and formats prompt-masked targets for `causal` models.
- `task_orders.py`: `resolve_task_orders` & `get_task_order` supporting `standard_cl_4task`, `standard_cl_5task`, and `large_15task` without cross-tier merge collisions.

### `src/models/`
- `lora_model.py`: `build_model` with safe hardware dtype resolution (`float32` default for T5 on T4, auto `bfloat16` on Ampere+, gradient checkpointing + `enable_input_require_grads`).
- `lora_utils.py`:
  - `extract_lora_matrices(model, adapter_name, live_tensors)` — preserves autograd graph when `live_tensors=True` and reads PEFT `scaling`.
  - `compute_svd` & `compute_diff_svd` — exact rank-$r$ / rank-$2r$ thin QR+SVD (`S` of length `r`).
  - `spectral_balance` — in-place rank-$r$ equalization with `target_layers` filtering and `alpha_blend`.
  - `merge_and_reset_lora` & `reset_lora_weights` — exact frozen-sum transitions for `olora` and independent resets for `oracle`.

### `src/training/`
- `orthogonal.py`: `OrthoRegularizer` ($\lambda_{\text{orth}}\sum_{j<t}\|A_t A_j^T\|_F^2 + \lambda_{\ell_2}(\|A_t\|_F^2 + \|B_t\|_F^2)$), optional orthogonal initialization projection, and `compute_subspace_utilization`.
- `spectral_balance.py`:
  - `SpectralRegularizer`: Differentiable SVD-free Rényi-2 excess SCI penalty.
  - `SpectralBalanceCallback`: Discrete `post_equalize` intervention with optional AdamW state reset.
  - `SpectralExtractionCallback`: Saves both active/cumulative SVD and per-task increment `delta_U, delta_S, delta_Vh`.
- `trainer.py`: `CLTrainer` supporting `zeroshot`, `oracle`, `seqft`, `olora`, partial-window gradient accumulation, `-100` target decoding guard, wall-clock timing, and held-out CKA representation drift probes (`cka_drift.json`).

### `src/analysis/`
- `spectral.py`: `compute_sir`, `compute_spectral_entropy`, `compute_effective_rank`, `compute_sci`, `compute_effective_rank_r2`, `compute_top_k_energy`, `compute_subspace_overlap`, `compute_top1_alignment`, `compute_principal_angles`, `compute_grassmann_distance`, `compute_pair_subspace_metrics`, `analyze_layer_spectrum`.
- `forgetting.py`: `compute_per_task_forgetting`, `compute_pairwise_interference`, `identify_vulnerable_tasks`, `identify_vulnerable_layers`.
- `correlation.py`: Constant-safe `spectral_forgetting_correlation`, `layer_level_correlation`, standardized `multi_metric_analysis`.
- `cka.py`: `linear_cka`, `kernel_cka`, `compute_layer_cka_matrix`.
- `visualize.py`: Headless Agg plots saving both `.pdf` and `.png`, handling negative `BWT` bars cleanly.
