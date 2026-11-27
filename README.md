# Spectral Anatomy of Forgetting in NLP Continual LoRA

**Diagnosis, Dynamics, and Spectral Balancing Interventions**

Mini Project 2 — IIIT Raichur, Nov 2026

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
├── scripts/
│   ├── run_phase1.py
│   ├── run_phase2_analysis.py
│   ├── run_phase3_intervention.py
│   └── run_phase4_extended.py
├── notebooks/
│   ├── 01_phase1_train.ipynb
│   └── 02_phase2_analysis.ipynb
└── tests/
    ├── test_benchmark.py
    ├── test_spectral.py
    ├── test_orthogonal.py
    └── test_pipeline_e2e.py
```
