# Spectral Anatomy of Forgetting in NLP Continual LoRA

**Causal Spectral Diagnostics and Variance-Preserving Balancing in Continual Low-Rank Adaptation**

*Preprint & Empirical Study — December 2026 (Phases 1–3 Complete on NVIDIA L40S, 86 Runs)*

> **Preprint Available:** Read [`paper/main.pdf`](paper/main.pdf) (Source: [`paper/main.tex`](paper/main.tex), BibTeX: [`paper/references.bib`](paper/references.bib), Verified Metrics Manifest: [`paper/metrics_manifest.json`](paper/metrics_manifest.json)).

## Key Experimental Findings (Phases 1–3, `google-t5/t5-large`, $r=8$)

Across 86 training/evaluation runs on Standard 4-Task NLP CL (`ag_news`, `amazon`, `dbpedia`, `yahoo`; 3 task orders $\times$ 3 seeds, $n=9$ runs per factorial cell, 144 adapted attention layers):

| Method | Balancing | AA $\uparrow$ | BWT $\uparrow$ | PG $\downarrow$ | Cum. SCI $\downarrow$ | Time |
|---|---|---:|---:|---:|---:|---:|
| Oracle (diag) | --- | $0.8936 \pm 0.0012$ | --- | $0.0000$ | $0.7456$ | 18.2m |
| SeqFT | None | $0.8465 \pm 0.0153$ | $-0.0655 \pm 0.0207$ | $-0.0020$ | $0.7619$ | 18.7m |
| SeqFT | SpectralReg ($\lambda=0.5$) | $0.8649 \pm 0.0098$ | $-0.0392 \pm 0.0117$ | $-0.0007$ | $0.1285$ | 26.8m |
| SeqFT | PostEqualize (epoch) | **$0.8732 \pm 0.0102$** | **$-0.0257 \pm 0.0130$** | $+0.0011$ | $0.1250$ | **18.7m** |
| O-LoRA | None | $0.8680 \pm 0.0047$ | $-0.0125 \pm 0.0062$ | $+0.0162$ | $0.5007$ | 21.2m |
| O-LoRA | SpectralReg ($\lambda=0.5$) | $0.8700 \pm 0.0054$ | $-0.0120 \pm 0.0053$ | $+0.0146$ | $0.1311$ | 28.7m |
| O-LoRA | PostEqualize (epoch) | **$0.8732 \pm 0.0037$** | $-0.0112 \pm 0.0050$ | **$+0.0119$** | $0.1250$ | **21.1m** |

1. **Spectral Collapse is Intrinsic (H1), Pooled SCI Correlation is Confounded (H2):** Independent single-task Oracle adapters naturally collapse ($\mathrm{SCI}=0.7456$, $r_{\mathrm{eff}}=1.932$, $83.7\%$ top-1 energy, peaking at $0.9342$ in late decoder blocks). Within individual algorithms ($n=54$), inflictor SCI does not predict forgetting ($|\rho| \le 0.19$, $p \ge 0.17$), whereas under O-LoRA ($\mathrm{Overlap}_V \approx 1.6 \times 10^{-9}$) unconstrained output-space overlap $\mathrm{Overlap}_U$ remains a strong invariant predictor of residual forgetting ($\rho = +0.470$, $p=0.0003$; persisting at $+0.432$, $p=0.0011$ after equalization).
2. **O-LoRA Implicitly Flattens $t \ge 1$ Spectra (H3):** Once orthogonality activates at $t \ge 1$, O-LoRA increments spontaneously halve SCI ($0.7542 \to 0.4088$) and shrink update norms by ${\sim}38\%$ ($2.024 \to 1.257$).
3. **Asymmetric Factorial Recovery & Factor-Norm Symmetry (H4):** Under `SeqFT`, epoch-level discrete `PostEqualize` (with AdamW moment reset) raises AA by $+0.0267$ ($9/9$ wins, Wilcoxon $p=0.0039$) and cuts forgetting by $61\%$ at zero runtime overhead, matching `O-LoRA + None`. Under `O-LoRA`, differentiable `SpectralReg` is statistically null ($+0.0020$, $4/9$ wins, $p=0.6523$; $+35\%$ runtime), whereas `PostEqualize` yields $+0.0052$ ($8/9$ wins, $p=0.0195$) via **plasticity recovery** ($\Delta\mathrm{PG}=-0.0042$, $p=0.0035$) tied to exact factor symmetry ($\|A\|_F = \|B\|_F = 0.913$ vs. $1.673/0.538$). On Order 0 Seed 42 ablations, `PostEqualize` every 10 steps reaches `AA = 0.8795` (`21.7m`), while per-step resets degrade (`0.8742`, `27.6m`) by starving AdamW momentum.

## Quick Start (Hardware-Agnostic via `--compute`)

All compute specifications (`device`, `dtype`, batch size, DataLoader workers, TF32, checkpointing) live purely in YAML overlays under `configs/compute/` (`l40s_48gb.yaml`, `t4_16gb.yaml`, `cpu.yaml`).

```bash
# 1. Install dependencies & package
pip install -r requirements.txt
pip install -e .

# 2. Verify all unit and E2E tests
pytest tests/ -v

# 3. Run Phase 1 — e.g. on L40S (SSH) or T4 (swap compute overlay)
python scripts/run_phase1.py --config configs/phase1_baseline.yaml --compute configs/compute/l40s_48gb.yaml --include-bounds

# 4. Run Phase 2 — diagnostic analysis (CPU, no GPU needed)
python scripts/run_phase2_analysis.py --config configs/phase2_analysis.yaml

# 5. Run Phase 3 — 2x3 factorial intervention (none vs differentiable SCI reg vs discrete equalization)
python scripts/run_phase3_intervention.py --config configs/phase3_intervention.yaml --compute configs/compute/l40s_48gb.yaml

# 6. Regenerate publication tables, figures & metrics manifest from exported results
python scripts/generate_paper_assets.py --bundle <path/to/final_server_bundle> --out paper/
```

## Documentation Index

- [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md) — Architectural & research decision log (ADR-001 through ADR-008)
- [docs/EXPERIMENT_MATHEMATICS.md](docs/EXPERIMENT_MATHEMATICS.md) — Complete mathematical specification (thin QR+SVD, O-LoRA, Rényi-2 SCI regularizer, subspace geometry, CKA, CL metrics)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Module map and API reference
- [docs/EXPERIMENT_GUIDE.md](docs/EXPERIMENT_GUIDE.md) — Step-by-step Kaggle T4 execution guide
- [docs/EXPERIMENTAL_SETUP_AND_DESIGN.md](docs/EXPERIMENTAL_SETUP_AND_DESIGN.md) — Experimental setup + every deliberate design choice (prompt/label/scoring convention, L1 orthogonality, controls) with rationale and Phase-1 validity notes

## Project Structure

```
spectral-forgetting-nlp/
├── configs/
│   ├── base.yaml                   # Shared defaults (model, LoRA, benchmarks, orders)
│   ├── phase1_baseline.yaml        # Phase 1: zeroshot, oracle, seqft, olora
│   ├── phase2_analysis.yaml        # Phase 2: spectral & interference diagnostics
│   ├── phase3_intervention.yaml    # Phase 3: 2x3 factorial + ablations
│   └── phase4_extended.yaml        # Phase 4: 15-task + optional LLaMA-2 QLoRA
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DESIGN_DECISIONS.md
│   ├── EXPERIMENT_GUIDE.md
│   ├── EXPERIMENT_MATHEMATICS.md
│   └── PROJECT_STATUS.md
├── src/
│   ├── data/                       # Disjoint-split benchmark loader & task orderings
│   ├── models/                     # T5/LLaMA LoRA setup, thin QR+SVD, merge-and-reset
│   ├── training/                   # CLTrainer, OrthoRegularizer, SpectralRegularizer, callbacks
│   ├── analysis/                   # Spectral metrics (SCI/SIR/H), pairwise forgetting, CKA, plots
│   └── utils/                      # Config inheritance, logging, deterministic seeding, CL metrics
├── paper/
│   ├── main.pdf                    # Compiled publication preprint (14 pages)
│   ├── main.tex                    # LaTeX preprint source
│   ├── references.bib              # Verified BibTeX bibliography
│   ├── metrics_manifest.json       # Single-source-of-truth metric export
│   ├── figures/                    # Vector PDF & PNG publication figures
│   └── tables/                     # Generated LaTeX tables
├── scripts/
│   ├── run_phase1.py
│   ├── run_phase2_analysis.py
│   ├── run_phase3_intervention.py
│   ├── run_phase4_extended.py
│   └── generate_paper_assets.py
├── notebooks/
│   ├── 01_phase1_train.ipynb
│   └── 02_phase2_analysis.ipynb
└── tests/
    ├── test_benchmark.py
    ├── test_spectral.py
    ├── test_orthogonal.py
    └── test_pipeline_e2e.py
```
