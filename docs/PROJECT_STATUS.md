# Project Status

**Spectral Anatomy of Forgetting in NLP Continual LoRA**
*Last updated: 2026-11-26*

---

## Overall Status: Core Code & Methodology Audited and Fixed · GPU Experiments Ready to Run

Following a full codebase and methodology audit, all structural bugs, config schema mismatches, train/eval data leakage issues, T5 `fp16` precision hazards, O-LoRA multi-task mechanics, and rank-$r$ QR+SVD / spectral balancing math flaws have been resolved. CPU unit tests pass locally; PyTorch/GPU experiments remain to be executed on Kaggle T4.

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

- **Verified full PyTorch + PEFT + Transformers suite (`C:\Users\kumar\venvs\py312\Scripts\python.exe`):**
  - `pytest tests/ -v`: **53 passed, 0 failed, 0 skipped** across [test_benchmark.py](file:///c:/Continual%20learning/spectral_forgetting/spectral-forgetting-nlp/tests/test_benchmark.py), [test_orthogonal.py](file:///c:/Continual%20learning/spectral_forgetting/spectral-forgetting-nlp/tests/test_orthogonal.py), [test_spectral.py](file:///c:/Continual%20learning/spectral_forgetting/spectral-forgetting-nlp/tests/test_spectral.py), and [test_pipeline_e2e.py](file:///c:/Continual%20learning/spectral_forgetting/spectral-forgetting-nlp/tests/test_pipeline_e2e.py) — including real `transformers.T5ForConditionalGeneration` + `peft.get_peft_model` O-LoRA + `SpectralRegularizer` + `Phase 2` analysis end-to-end.

---

## Next Execution Milestones (On Kaggle T4)

1. **Pre-flight GPU verification:** Run `pytest tests/ -v` on Kaggle (all 4 test modules including PyTorch E2E tests), then run 1 order × 1 seed sanity checks (`zeroshot`, `oracle`, `seqft`, `olora`).
2. **Phase 1:** Run baseline reproduction + spectral snapshot extraction across 3 orders × 3 seeds.
3. **Phase 2:** Run CPU diagnostic pipeline (`scripts/run_phase2_analysis.py`) and inspect correlation tables & figures.
4. **Phase 3:** Run 2×3 factorial (`{seqft, olora} × {none, spectral_reg, post_equalize}`) + mechanism/frequency/layer ablations.
5. **Phase 4 (if Phase 1–3 confirm hypothesis):** Run 15-task (`large_15task`) and optional LLaMA-2 QLoRA validation.
