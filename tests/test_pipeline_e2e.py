"""
End-to-end smoke tests for CLTrainer and Phase 2 diagnostic analysis.

Uses a lightweight synthetic PyTorch seq2seq-compatible mock model so the entire
training, O-LoRA merge-and-reset, SpectralRegularizer, SpectralBalanceCallback,
SpectralExtractionCallback, and Phase 2 analysis pipeline can be verified on CPU
in seconds without downloading T5-large.

Run: pytest tests/test_pipeline_e2e.py -v
"""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn
from torch.utils.data import Dataset

from scripts.run_phase2_analysis import run_analysis
from src.training.callbacks import LoggingCallback, MetricTrackingCallback
from src.training.spectral_balance import (
    SpectralBalanceCallback,
    SpectralExtractionCallback,
)
from src.training.trainer import CLTrainer


class _TinyDataset(Dataset):
    def __init__(self, n: int = 12, label_val: int = 1):
        self.x = torch.randint(1, 10, (n, 6))
        self.mask = torch.ones((n, 6), dtype=torch.long)
        self.labels = torch.full((n, 4), label_val, dtype=torch.long)
        self.labels[:, 2:] = -100

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return {
            "input_ids": self.x[idx],
            "attention_mask": self.mask[idx],
            "labels": self.labels[idx],
        }

    def select(self, indices):
        ds = _TinyDataset(len(indices), 1)
        ds.x = self.x[list(indices)]
        ds.mask = self.mask[list(indices)]
        ds.labels = self.labels[list(indices)]
        return ds


class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def batch_decode(self, tensor, skip_special_tokens=True):
        return [" ".join(str(int(v)) for v in row if v > 0) for row in tensor]


class _TinyLoRALayer(nn.Module):
    def __init__(self, d: int = 16, r: int = 4):
        super().__init__()
        self.base_layer = nn.Linear(d, d, bias=False)
        self.base_layer.weight.requires_grad = False
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d, bias=False)})
        self.scaling = {"default": 2.0}
        self.active_adapter = "default"

    def forward(self, x):
        return self.base_layer(x) + self.scaling["default"] * self.lora_B["default"](
            self.lora_A["default"](x)
        )


class _TinySeq2SeqModel(nn.Module):
    def __init__(self, vocab: int = 16, d: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.enc_proj = _TinyLoRALayer(d, r=4)
        self.head = nn.Linear(d, vocab)
        for p in self.emb.parameters():
            p.requires_grad = False
        for p in self.head.parameters():
            p.requires_grad = False

    def get_encoder(self):
        parent = self

        class _Enc:
            def __call__(self, input_ids, attention_mask=None, output_hidden_states=True, return_dict=True):
                h = torch.relu(parent.enc_proj(parent.emb(input_ids)))
                return SimpleNamespace(hidden_states=(h, h))

        return _Enc()

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        h = torch.relu(self.enc_proj(self.emb(input_ids)))
        logits = self.head(h[:, :4, :])
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(loss=loss, logits=logits)

    def generate(self, input_ids, attention_mask=None, max_new_tokens=8, **kwargs):
        return torch.ones((input_ids.shape[0], 2), dtype=torch.long, device=input_ids.device)

    def save_pretrained(self, path):
        pass


class _TinyBenchmark:
    task_list = ["ag_news", "amazon", "dbpedia"]

    def __len__(self):
        return len(self.task_list)

    def __iter__(self):
        for idx, t in enumerate(self.task_list):
            yield idx, t, _TinyDataset(10, idx + 1), _TinyDataset(8, idx + 1)


@pytest.mark.parametrize("method,sb_cfg", [
    ("seqft", {"enabled": False, "mode": "none"}),
    ("seqft", {"enabled": True, "mode": "spectral_reg", "lambda_spec": 0.5}),
    ("seqft", {"enabled": True, "mode": "post_equalize", "frequency": "epoch"}),
    ("olora", {"enabled": True, "mode": "spectral_reg", "lambda_spec": 0.5}),
    ("olora", {"enabled": True, "mode": "post_equalize", "frequency": "epoch"}),
    ("oracle", {"enabled": False, "mode": "none"}),
])
def test_e2e_trainer_and_phase2_analysis(tmp_path, method, sb_cfg):
    cfg = {
        "model": {"type": "seq2seq", "dtype": "float32"},
        "training": {
            "batch_size": 4,
            "gradient_accumulation_steps": 2,
            "num_epochs": 1,
            "learning_rate": 1e-2,
            "eval_max_new_tokens": 4,
        },
        "method": {"name": method, "lambda_orth": 0.5},
        "spectral_balance": sb_cfg,
        "cka": {"enabled": True, "num_probe_samples": 6},
    }
    run_dir = tmp_path / "phase1" / f"{method}_order0_seed42"
    model = _TinySeq2SeqModel()
    tok = _TinyTokenizer()
    bench = _TinyBenchmark()

    callbacks = [
        LoggingCallback(),
        MetricTrackingCallback(output_dir=run_dir / "results"),
        SpectralExtractionCallback(save_dir=run_dir / "spectral_data"),
    ]
    if sb_cfg.get("mode") == "post_equalize":
        callbacks.append(SpectralBalanceCallback(frequency="epoch"))

    trainer = CLTrainer(
        model=model, tokenizer=tok, benchmark=bench, config=cfg,
        callbacks=callbacks, device="cpu", output_dir=run_dir,
    )
    metrics = trainer.train()
    assert 0.0 <= metrics["AA"] <= 1.0
    assert (run_dir / "acc_matrix.npy").exists()

    import json
    with open(run_dir / "final_results.json", "w") as f:
        json.dump({
            "run_name": run_dir.name,
            "method": method,
            "order_idx": 0,
            "seed": 42,
            "metrics": metrics,
            "acc_matrix": trainer.acc_matrix.tolist(),
        }, f)

    if method != "oracle":
        out_p2 = tmp_path / "phase2"
        figs_p2 = tmp_path / "figs"
        tabs_p2 = tmp_path / "tabs"
        summary = run_analysis(tmp_path / "phase1", out_p2, figs_p2, tabs_p2)
        assert summary["num_pairwise_observations"] == 3
        assert (out_p2 / "phase2_analysis_summary.json").exists()
        assert (tabs_p2 / "method_comparison.tex").exists()


def test_load_reference_accs_roundtrip(tmp_path):
    import json
    from src.utils.metrics import compute_cl_metrics, load_reference_accs

    zs_dir = tmp_path / "zeroshot_order0_seed42"
    or_dir = tmp_path / "oracle_order0_seed42"
    zs_dir.mkdir()
    or_dir.mkdir()
    (zs_dir / "final_results.json").write_text(json.dumps({"acc_matrix": [[0.1, 0.2], [0.1, 0.2]]}))
    (or_dir / "final_results.json").write_text(json.dumps({"acc_matrix": [[0.9, 0.0], [0.0, 0.8]]}))

    base, oracle = load_reference_accs(tmp_path, order_idx=0, seed=42)
    assert np.allclose(base, [0.1, 0.2])
    assert np.allclose(oracle, [0.9, 0.8])
    m = compute_cl_metrics(np.array([[0.85, 0.0], [0.80, 0.78]]), baseline_accs=base, oracle_accs=oracle)
    assert m["mean_plasticity_gap"] == pytest.approx(0.035)


def test_phase2_oracle_diagonal_and_within_method_summary(tmp_path):
    import json

    p1 = tmp_path / "p1"
    for name, acc, aa, bwt in [
        ("oracle_order0_seed42", [[0.9, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 0.85]], 0.283, -0.85),
        ("seqft_order0_seed42", [[0.9, 0.0, 0.0], [0.7, 0.85, 0.0], [0.6, 0.75, 0.9]], 0.75, -0.20),
    ]:
        rd = p1 / name
        rd.mkdir(parents=True)
        (rd / "final_results.json").write_text(json.dumps({
            "run_name": name,
            "method": name.split("_")[0],
            "order_idx": 0,
            "seed": 42,
            "metrics": {"AA": aa, "BWT": bwt, "FWT": 0.0},
            "acc_matrix": acc,
        }))

    summary = run_analysis(p1, tmp_path / "p2", tmp_path / "figs", tmp_path / "tabs")
    assert summary["method_metrics"]["oracle"]["AA"] == pytest.approx(0.85)
    assert summary["method_metrics"]["oracle"]["BWT"] is None
    tex = (tmp_path / "tabs" / "method_comparison.tex").read_text()
    assert "oracle & 0.850" in tex and "---" in tex


def test_real_peft_tiny_t5_olora_and_spectral_reg(tmp_path):
    """Verify real transformers T5ForConditionalGeneration + real PEFT LoRA end-to-end."""
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")

    t5_cfg = transformers.T5Config(
        vocab_size=32,
        d_model=16,
        d_kv=4,
        d_ff=32,
        num_layers=2,
        num_heads=2,
        decoder_start_token_id=0,
        pad_token_id=0,
        eos_token_id=1,
    )
    base_model = transformers.T5ForConditionalGeneration(t5_cfg)
    lora_cfg = peft.LoraConfig(
        r=4,
        lora_alpha=16,
        target_modules=["q", "v"],
        task_type=peft.TaskType.SEQ_2_SEQ_LM,
        bias="none",
    )
    model = peft.get_peft_model(base_model, lora_cfg)

    cfg = {
        "model": {"type": "seq2seq", "dtype": "float32"},
        "training": {
            "batch_size": 4,
            "eval_batch_size": 4,
            "gradient_accumulation_steps": 1,
            "num_epochs": 1,
            "learning_rate": 5e-3,
            "eval_max_new_tokens": 3,
        },
        "method": {"name": "olora", "lambda_orth": 0.5},
        "spectral_balance": {"enabled": True, "mode": "spectral_reg", "lambda_spec": 0.5},
        "cka": {"enabled": True, "num_probe_samples": 4},
    }
    run_dir = tmp_path / "real_peft_t5"
    trainer = CLTrainer(
        model=model,
        tokenizer=_TinyTokenizer(),
        benchmark=_TinyBenchmark(),
        config=cfg,
        callbacks=[
            MetricTrackingCallback(output_dir=run_dir / "results"),
            SpectralExtractionCallback(save_dir=run_dir / "spectral_data"),
        ],
        device="cpu",
        output_dir=run_dir,
    )
    metrics = trainer.train()
    assert 0.0 <= metrics["AA"] <= 1.0
    assert (run_dir / "cka_drift.json").exists()
    # Verify rank-4 SVD was saved (8 LoRA q/v layers in 2-layer T5: enc 2*(q,v)=4 + dec SA 2*(q,v)=4 + dec XA 2*(q,v)=4 = 12)
    t0_pts = [p for p in (run_dir / "spectral_data" / "task_0_ag_news").glob("*.pt") if not p.stem.endswith("_AB")]
    assert len(t0_pts) == 12
    sample = torch.load(t0_pts[0], map_location="cpu", weights_only=False)
    assert sample["S"].shape == (4,)
