# Project Status

**Spectral Anatomy of Forgetting in NLP Continual LoRA**
*Last updated: 2026-12-04*

---

## Overall Status: Phases 1–3 Complete (86 Runs on L40S) · Preprint Compiled (`paper/main.pdf`) · Phase 4 Excluded/Future Work

All Phase 1–3 continual learning experiments (`86` total runs across `zeroshot`, `oracle`, `seqft`, `olora`, the `2×3` spectral balancing factorial, and 3 ablation sweeps) have completed cleanly in `bfloat16` on NVIDIA L40S (48 GB). Local Phase 2 reporting fixes (`oracle` diagonal AA + within-method Spearman correlations), publication figure/table/manifest generation (`scripts/generate_paper_assets.py`), and the 14-page LaTeX preprint ([`paper/main.pdf`](../paper/main.pdf)) are complete and verified. Phase 4 (`large_15task` / LLaMA-2 QLoRA) is intentionally excluded from this release as future work.

---

## Audit & Fix Summary

| Component | Status | Notes |
|---|---|---|
| Configs (`configs/*.yaml`) | Fixed & Verified | Unified keys (`lora.r`, `training.batch_size`, `task_orders` per tier, `method_configs`, `ablations`); added `standard_cl_5task` and `boolq` |
| Data (`src/data/`) | Fixed & Verified | Disjoint `train`/`eval` splits, stratified subsampling, T5 `-100` label pad masking, causal LM tokenization, `datasets >= 4.0` safe |
| Models & QR+SVD (`src/models/`) | Fixed | `float32` default for T5 on T4, rank-$r$ thin QR+SVD (`compute_svd`, `compute_diff_svd`), rank-$r$ `spectral_balance`, exact `merge_and_reset_lora` |
| Training (`src/training/`) | Fixed | True multi-task O-LoRA (`OrthoRegularizer` + frozen sum), differentiable Rényi-2 `SpectralRegularizer`, partial grad-accum flush, `zeroshot` + `oracle` modes, CKA drift probes |
| Analysis (`src/analysis/`) | Fixed & Verified | Rank-collapse safe `compute_sir`, `compute_sci`, input/output overlap ($V, U$), pairwise interference $F_{j \to t}$, canonical layer vulnerability, negative-bar plot support |
| Phase Scripts (`scripts/`) | Fixed & Expanded | Non-mutating config copies, fixed `oracle` diagonal + within-method Phase 2 correlations, plus `generate_paper_assets.py` |
| Publication Preprint (`paper/`) | Compiled & Verified | `main.pdf` (14 pages), `main.tex`, verified `references.bib`, vector figures, LaTeX tables, and `metrics_manifest.json` |
| Design & Math Docs (`docs/`) | Created & Synced | Added `DESIGN_DECISIONS.md` (ADR-001 to ADR-008) and `EXPERIMENT_MATHEMATICS.md` |

---

## Test Verification Status

- **Verified full PyTorch + PEFT + Transformers test suite:**
  - `python -m pytest tests/ -v`: **58 passed, 0 failed, 0 skipped** across [test_benchmark.py](../tests/test_benchmark.py), [test_orthogonal.py](../tests/test_orthogonal.py), [test_spectral.py](../tests/test_spectral.py), and [test_pipeline_e2e.py](../tests/test_pipeline_e2e.py) — including real `transformers.T5ForConditionalGeneration` + `peft.get_peft_model` O-LoRA + `SpectralRegularizer`, `SeqFT` + `spectral_reg`/`post_equalize`, mixed-device `compute_diff_svd`, and Phase 2 `oracle` diagonal + within-method correlation analysis end-to-end.

---

## Execution & Publication Status

1. **Phase 1 & 2 (Done on L40S, 36 runs):** Verified `zeroshot` (`0.0000`), `oracle` diagonal (`0.8936 ± 0.0012`), `seqft` (`0.8465`), and `olora` (`0.8680`) × 3 orders × 3 seeds + within-method causal confound isolation (`Overlap_U` $\rho=+0.470$ under O-LoRA).
2. **Phase 3 Factorial & Ablations (Done on L40S, 50 runs):** Completed `2×3` factorial (`SeqFT + PostEqualize = 0.8732`, 61% BWT reduction; `O-LoRA + PostEqualize = 0.8732`, significant plasticity recovery $\Delta\mathrm{PG}=-0.0042$) and 14 ablations (`PostEqualize 10_steps` peak `0.8795`).
3. **Preprint & Release Artifacts (Done):** Compiled [`paper/main.pdf`](../paper/main.pdf) via `pdflatex` + `bibtex` with deterministic metric verification in [`paper/metrics_manifest.json`](../paper/metrics_manifest.json).
4. **Phase 4 (Excluded from Current Study / Future Work):** `scripts/run_phase4_extended.py` (`large_15task` + optional LLaMA-2 QLoRA) remains staged for follow-up scale validation.
