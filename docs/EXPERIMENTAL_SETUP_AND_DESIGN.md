# Experimental Setup & Deliberate Design Choices

**Spectral Anatomy of Forgetting in NLP Continual LoRA**
*Locked before Phase 1 — last updated 2026-11-27*

This document records the experimental setup and every deliberate deviation from
(a) the proposal and (b) the official O-LoRA reference (`cmnfriend/O-LoRA`), with
the rationale for each and an explicit note on whether it affects the validity of
Phase 1 results. **All choices here are frozen before any GPU compute is spent**,
so Phase 1 does not need to be re-run once these are in place.

---

## 1. Experimental Setup (summary)

| Component | Value |
|---|---|
| Backbone | `google/t5-large` (~770M), text-to-text (encoder–decoder) |
| PEFT | LoRA on `{q, v}` attention projections, `r=8`, `α=32` (γ=α/r=4), dropout 0.05 |
| Paradigm | Task-incremental continual learning; one task at a time, task identity available at train time |
| Methods (Phase 1) | `zeroshot`, `oracle` (independent per-task), `seqft`, `olora` |
| Methods (Phase 3) | 2×3 factorial: `{seqft, olora} × {none, spectral_reg, post_equalize}` |
| Benchmarks | `standard_cl_4task` (AG News→Amazon→DBpedia→Yahoo), `standard_cl_5task` (+Yelp), `large_15task` |
| Orders × Seeds | 3 task orders × 3 seeds `{42,123,456}` |
| Scoring | Generation + normalized exact match (see §2.3) |
| Compute | L40S (bf16, batch 32, 5 epochs, 5000 train/1000 eval samples) / T4 (fp32, batch 8, 3 epochs, 2000/500) via `configs/compute/*` overlays |

CL metrics (`src/utils/metrics.py`): Average Accuracy (AA), Backward Transfer
(BWT), Forward Transfer (FWT, needs `zeroshot`), plasticity gap (needs `oracle`),
and pairwise interference `F_{j→t} = a_{t-1,j} − a_{t,j}`.

---

## 2. Deliberate design choices (and why they do **not** invalidate Phase 1)

### 2.1 Text-to-text generation, not a classification head
**Choice.** Every task is cast as conditional generation of the label string,
not a per-task linear classification head.
**Rationale.** This is the standard protocol in the NLP CL / O-LoRA line of work
(O-LoRA, LB-CL, GainLoRA all use T5 text-to-text). A per-task head would leak task
identity into the architecture and make the LoRA-subspace spectral analysis — the
entire point of this project — ill-defined, because forgetting would partly live
in the heads rather than in `ΔW`.
**Validity.** Intentional and load-bearing; keep.

### 2.2 O-LoRA prompt convention + natural label surface forms *(changed vs the first draft)*
**Choice.** Inputs are rendered as

```
<instruction>
Options: <label_1>, <label_2>, ...
<input block>
Answer:
```

and labels use natural, spaced, punctuation-light strings from O-LoRA's
`labels.json` — e.g. `Science or Technology` (not `Sci/Tech`),
`Educational Institution` (not `EducationalInstitution`),
`Not entailment` (not `Not-entailment`). The instruction + Option list are placed
**before** the (possibly long) input block so the valid label set always survives
`max_length` truncation.

**Rationale.** The earlier draft used terse prompts (`"classify news: {text}"`),
CamelCase/`&`/`/` labels, and *no* Option list. On a ~800M model that produces two
failure modes that would contaminate the forgetting signal:
1. **Label-format drift mis-scored as forgetting.** A partially-forgotten model
   emitting `Science` or `Education` instead of `EducationalInstitution`, or
   inserting a space/synonym, scores 0 — mixing surface drift with true semantic
   forgetting, which is exactly the quantity we correlate against spectra.
2. **Broken zero-shot / FWT.** Vanilla `t5-large` is **not** instruction-tuned
   (unlike FLAN-T5). With no Option list it cannot guess the exact label vocabulary,
   so `a_{0,j}` collapses to ~0 and FWT becomes meaningless. The explicit Option
   list constrains the output set and gives a well-posed zero-shot baseline.

**Validity.** This is applied **identically to every method** (`zeroshot`,
`oracle`, `seqft`, `olora`, and all Phase 3 cells) and **every benchmark tier**, so
all within-study comparisons (SeqFT vs O-LoRA vs balancing) are internally
consistent. HF label **index order is unchanged** — only surface strings changed —
so no label is silently remapped. Because it is fixed before Phase 1, it causes no
re-run.
**One caveat (not a correctness issue):** absolute AA numbers are therefore
comparable *within this study*; they are only *approximately* comparable to
published O-LoRA numbers, which also use full (non-subsampled) test sets — see §2.7.

### 2.3 Normalized exact-match scoring *(changed vs the first draft)*
**Choice.** `benchmark.normalize_answer` lowercases, maps punctuation → space, and
collapses whitespace; prediction and gold are compared after this normalization
(was: raw `strip().lower()`).
**Rationale.** Matches O-LoRA's `compute_metrics.py`. Makes scoring robust to a
trailing period, case, or spacing around punctuation, so only genuine
semantic/label errors count against accuracy.
**Validity.** Symmetric on pred and gold, applied everywhere; cannot inflate one
method over another. Safe.

### 2.4 Orthogonality penalty = entrywise **L1** by default *(changed vs the first draft)*
**Choice.** `method.ortho_norm` selects the O-LoRA penalty form; the default is
`"l1"` — `Σ_{j<t} Σ_{ab} |(A_t A_j^T)_{ab}|` — matching the official
`cmnfriend/O-LoRA` code (`torch.abs(mm(A_new, A_old.T)).sum()`). `"fro_sq"` keeps
the squared-Frobenius form written in the O-LoRA *paper*. `λ_orth = 0.5`.
**Rationale.** The earlier code used squared Frobenius (paper form); the official
*implementation* that produced the reported ~76% numbers uses L1. For a faithful,
recognizable O-LoRA baseline we default to the implementation. The two differ in
scale and gradient shape; L1 at `λ=0.5` reproduces the official baseline regime.
**Validity.** A baseline-definition choice, fixed before Phase 1. If you later want
the paper form, it's a one-line config flip (`ortho_norm: "fro_sq"`) — but do not
mix the two within one comparison table.

### 2.5 Exact merge-and-reset as the O-LoRA mechanism
**Choice.** Past adapters are merged into the frozen base weight and `(A,B)` reset
each task, rather than keeping T live summed adapters.
**Rationale/Validity.** Mathematically identical forward to the official frozen-sum
(`W_eff + γ B_t A_t = W_0 + Σ_{j<t} γ B_j A_j + γ B_t A_t`), verified by
`tests/test_orthogonal.py::test_merge_and_reset_lora_preserves_forward_exactly`.
O(1) memory in T. The orthogonality penalty still sees all stored `A_j`. Safe.

### 2.6 Spectral diagnostics and interventions
**Choice.** Rank-`r` thin-QR+SVD for exact `ΔW` spectra (no 1024-dim roundoff
tail); SeqFT per-task increment via rank-`2r` stacked SVD. Phase 3 offers a
differentiable SVD-free Rényi-2 SCI regularizer (`spectral_reg`) and a discrete
norm-preserving equalization (`post_equalize`).
**Rationale/Validity.** Both interventions **preserve `‖ΔW‖_F`** (the SCI penalty is
scale-invariant; `post_equalize` renormalizes), so they redistribute spectral
energy *without* changing update magnitude — the correct control for isolating the
spectral-shape effect from a raw learning-rate/magnitude effect. Covered by
`tests/test_spectral.py` and the real-T5 E2E test.

### 2.7 Subsampling and fixed eval set
**Choice.** Stratified `samples_per_task` train / `eval_samples_per_task` eval
subsets; the eval subset is drawn with a **fixed `eval_seed` (42)** independent of
the training seed.
**Rationale.** Fits compute budget and keeps classes balanced; the fixed eval seed
means all 3 training seeds are scored on the *identical* held-out set, so cross-seed
variance reflects training stochasticity only (not eval resampling).
**Validity.** Internally consistent. Absolute numbers are on a subsampled test set,
so treat the paper's ~76% as a *regime* reference, not an exact target (§2.2).

### 2.8 Precision per hardware
**Choice.** bf16 on L40S (Ada, native), fp32 on T4 (Turing). LoRA params kept fp32
under a low-precision base.
**Rationale/Validity.** T5 is bf16-native, so bf16 is numerically safe on L40S and
avoids the fp16→NaN hazard; fp32 is the safe T4 fallback. Precision is a hardware
knob, not an experimental variable — but for the *reported* numbers, keep the whole
study on one precision (L40S/bf16) so a precision change is never confounded with a
method effect.

---

## 3. Factorial completeness check (nothing core missing)

The Phase 3 `{seqft, olora} × {none, spectral_reg, post_equalize}` grid yields:

| | none | spectral_reg | post_equalize |
|---|---|---|---|
| **seqft** | SeqFT lower bound | plain balancing, no orthogonality (diff.) | plain balancing, no orthogonality (discrete) |
| **olora** | O-LoRA baseline | O-LoRA + balancing (diff.) | O-LoRA + balancing (discrete) |

Plus Phase 1 `zeroshot` (FWT baseline) and `oracle` (plasticity ceiling). This
covers every comparison named in the plan: O-LoRA-no-balancing, SeqFT+balancing,
and plain-balancing-without-orthogonality are all present, and the diff-vs-discrete
axis lets you separate the balancing *mechanism* from the optimizer disruption.

**Optional strengthening (not required for the claim):** a multi-task (MTL) joint
upper bound; the proposal cites it (~86–88%) but it is a nice-to-have, not needed
for the diagnostic hypotheses.

---

## 4. Known caveats that are *not* bugs (note them in the write-up)

- **Task identity in the prompt.** Including an instruction/Option list per task is
  the task-incremental convention O-LoRA uses; it does not make this task-free CL.
  State the setting explicitly.
- **Phase 2 pairwise-interference pooling.** Each inflictor-`t` spectral value is
  repeated across its victims `j<t`, so pooled Spearman observations are not fully
  independent — report `overlap_V/U` (which vary per pair) as the cleaner H2 test and
  treat pooled p-values as exploratory.
- **`post_equalize @ frequency="task"`** is applied once before eval and is a
  deliberate ablation point (ADR-004), not the recommended operating mode.

---

## 5. Pre-launch checklist (so Phase 1 is right the first time)

1. `pip install -r requirements.txt && pip install -e .` on the L40S, then
   `pytest tests/ -v` (expect 53 passed).
2. **Data preflight** — load every task's train+eval split once (8 samples each) to
   confirm `datasets` resolves them (watch `super_glue` for Phase 4).
3. **Phase 0 sanity** (1 order × 1 seed): confirm `oracle` diagonal is strong,
   `olora` beats `seqft` on AA/BWT, and saved `S` vectors are length-8. If
   `olora ≤ seqft`, stop and debug before the matrix — every downstream spectral
   correlation is conditioned on that gap.
4. Launch Phase 1 with `--include-bounds` so `zeroshot`/`oracle` run first and FWT /
   plasticity are populated. `env.json` + `resolved_config.yaml` are written per run
   for reproducibility.
