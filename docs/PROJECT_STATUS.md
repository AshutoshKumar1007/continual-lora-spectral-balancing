# Project Status

**Spectral Anatomy of Forgetting in NLP Continual LoRA**
*Last updated: 2026-12-03*

---

## Overall Status: Core Code Audited & Verified · Phase 1 & 2 Complete on L40S · Phase 3 Ready

Following a full codebase and methodology audit, all structural bugs, config schema mismatches, train/eval data leakage issues, T5 `fp16` precision hazards, O-LoRA multi-task mechanics, and rank-$r$ QR+SVD / spectral balancing math flaws have been resolved. Phase 1 (36 runs across `zeroshot`, `oracle`, `seqft`, `olora`) and Phase 2 diagnostic analysis are complete on NVIDIA L40S (48 GB); Phase 3 (`seqft`/`olora` × `spectral_reg`/`post_equalize` + ablations) and Phase 4 scripts are ready for execution.

---

## Audit & Fix Summary

| Component | Status | Notes |
|---|---|---|
| Configs (`configs/*.yaml`) | Fixed & Verified | Unified keys (`lora.r`, `training.batch_size`, `task_orders` per tier, `method_configs`, `ablations`); added `standard_cl_5task` and `boolq` |
| Data (`src/data/`) | Fixed & Verified | Disjoint `train`/`eval` splits, stratified subsampling, T5 `-100` label pad masking, causal LM tokenization, `datasets >= 4.0` safe |
| Models & QR+SVD (`src/models/`) | Fixed | `float32` default for T5 on T4, rank-$r$ thin QR+SVD (`compute_svd`, `compute_diff_svd`), rank-$r$ `spectral_balance`, exact `merge_and_reset_lora` |
| Training (`src/training/`) | Fixed | True multi-task O-LoRA (`OrthoRegularizer` + frozen sum), differentiable Rényi-2 `SpectralRegularizer`, partial grad-accum flush, `zeroshot` + `oracle` modes, CKA drift probes |
| Analysis (`src/analysis/`) | Fixed & Verified | Rank-collapse safe `compute_sir`, `compute_sci`, input/output overlap ($V, U$), pairwise interference $F_{j \to t}$, canonical layer vulnerability, negative-bar plot support |
| Phase Scripts (`scripts/`) | Fixed | Non-mutating config copies, aligned Phase 1–4 CLI & schema, automated Phase 2 tables & plots |
| Design & Math Docs (`docs/`) | Created & Synced | Added `DESIGN_DECISIONS.md` (ADR-001 to ADR-008) and `EXPERIMENT_MATHEMATICS.md` |

---

## Test Verification Status

- **Verified full PyTorch + PEFT + Transformers test suite:**
  - `pytest tests/ -v`: **57 passed, 0 failed, 0 skipped** across [test_benchmark.py](../tests/test_benchmark.py), [test_orthogonal.py](../tests/test_orthogonal.py), [test_spectral.py](../tests/test_spectral.py), and [test_pipeline_e2e.py](../tests/test_pipeline_e2e.py) — including real `transformers.T5ForConditionalGeneration` + `peft.get_peft_model` O-LoRA + `SpectralRegularizer`, `SeqFT` + `spectral_reg`/`post_equalize`, mixed-device `compute_diff_svd`, and Phase 2 analysis end-to-end.

---

## Execution Roadmap (L40S 48 GB / Kaggle T4)

1. **Pre-flight & Phase 1 (Done on L40S):** Verified test suite + 36 baseline & spectral runs (`zeroshot`, `oracle`, `seqft`, `olora` × 3 orders × 3 seeds).
2. **Phase 2 (Done):** Executed CPU diagnostic pipeline (`scripts/run_phase2_analysis.py`) + within-method spectral/overlap correlation and CKA checks.
3. **Phase 3 (Ready via `scripts/run_stage3_l40s.sh`):** Run `{seqft, olora} × {spectral_reg, post_equalize}` factorial + `mechanism`/`frequency`/`layer_selection` ablations.
4. **Phase 4 (Pending Phase 3):** Run 15-task (`large_15task`) and optional LLaMA-2 QLoRA validation via `scripts/run_phase4_extended.py`.
