"""
Tests for O-LoRA orthogonal regularization, rank-r QR+SVD, and spectral balancing.

Requires PyTorch (skipped cleanly if torch is not installed in local CPU env).
Run: pytest tests/test_orthogonal.py -v
"""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from src.models.lora_utils import (
    compute_diff_svd,
    compute_svd,
    extract_lora_matrices,
    merge_and_reset_lora,
    spectral_balance,
)
from src.training.orthogonal import OrthoRegularizer, compute_subspace_utilization
from src.training.spectral_balance import SpectralRegularizer


class _MockLoRALayer(nn.Module):
    def __init__(self, in_f: int, out_f: int, r: int = 4, alpha: int = 16):
        super().__init__()
        self.base_layer = nn.Linear(in_f, out_f, bias=False)
        self.base_layer.weight.requires_grad = False
        self.lora_A = nn.ModuleDict({"default": nn.Linear(in_f, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, out_f, bias=False)})
        self.scaling = {"default": alpha / r}
        self.active_adapter = "default"
        nn.init.normal_(self.lora_B["default"].weight, std=0.2)

    def forward(self, x):
        return self.base_layer(x) + self.scaling["default"] * self.lora_B["default"](
            self.lora_A["default"](x)
        )


class _MockLoRAModel(nn.Module):
    def __init__(self, d_in: int = 32, d_out: int = 24, r: int = 4):
        super().__init__()
        self.l1 = _MockLoRALayer(d_in, d_out, r=r)
        self.l2 = _MockLoRALayer(d_in, d_out, r=r)

    def forward(self, x):
        return self.l1(x) + self.l2(x)


class TestOrthoRegularizer:
    def test_no_past_tasks(self):
        reg = OrthoRegularizer(lambda_orth=1.0)
        current = {"layer1": {"A": torch.randn(4, 16), "B": torch.randn(32, 4)}}
        assert reg.compute_loss(current, device="cpu").item() == pytest.approx(0.0)

    def test_orthogonal_no_penalty(self):
        reg = OrthoRegularizer(lambda_orth=1.0)
        Q, _ = torch.linalg.qr(torch.randn(16, 8))
        reg.register_task({"layer1": {"A": Q[:, :4].T, "B": torch.randn(32, 4)}})
        loss = reg.compute_loss(
            {"layer1": {"A": Q[:, 4:8].T, "B": torch.randn(32, 4)}}, device="cpu"
        )
        assert loss.item() < 1e-5

    def test_live_gradient_flow(self):
        reg = OrthoRegularizer(lambda_orth=1.0, lambda_l2=0.1)
        A_past = torch.randn(4, 16)
        reg.register_task({"layer1": {"A": A_past, "B": torch.randn(24, 4)}})
        A_curr = torch.randn(4, 16, requires_grad=True)
        B_curr = torch.randn(24, 4, requires_grad=True)
        loss = reg.compute_loss({"layer1": {"A": A_curr, "B": B_curr}}, device="cpu")
        loss.backward()
        assert A_curr.grad is not None and torch.norm(A_curr.grad) > 0
        assert B_curr.grad is not None and torch.norm(B_curr.grad) > 0


class TestSubspaceUtilization:
    def test_single_task(self):
        util = compute_subspace_utilization([{"layer1": torch.randn(4, 16)}], total_dim=16)
        assert 0.0 < util["layer1"] < 1.0

    def test_empty(self):
        assert compute_subspace_utilization([]) == {}


class TestQRSVDAndSpectralBalancing:
    def test_thin_qr_svd_exact_rank_and_reconstruction(self):
        model = _MockLoRAModel(d_in=32, d_out=24, r=4)
        mats = extract_lora_matrices(model)
        svd = compute_svd(mats, compute_full=False)
        for name, d in svd.items():
            assert d["S"].shape == (4,)
            assert d["U"].shape == (24, 4)
            assert d["Vh"].shape == (4, 32)
            assert d["rank"] == 4
            recon = d["U"] @ torch.diag(d["S"]) @ d["Vh"]
            exact = mats[name]["scaling"] * (mats[name]["B"] @ mats[name]["A"])
            assert torch.allclose(recon, exact, atol=1e-4)

    def test_compute_diff_svd(self):
        m1 = _MockLoRAModel(d_in=32, d_out=24, r=4)
        p1 = extract_lora_matrices(m1)
        with torch.no_grad():
            m1.l1.lora_B["default"].weight.add_(0.1)
        p2 = extract_lora_matrices(m1)
        diff = compute_diff_svd(p2, p1)
        d_recon = diff["l1"]["U"] @ torch.diag(diff["l1"]["S"]) @ diff["l1"]["Vh"]
        exact_diff = p2["l1"]["scaling"] * (
            p2["l1"]["B"] @ p2["l1"]["A"] - p1["l1"]["B"] @ p1["l1"]["A"]
        )
        assert torch.allclose(d_recon, exact_diff, atol=1e-4)

    def test_compute_diff_svd_handles_mixed_dtype_and_device_contract(self):
        class _FakeTensorTo:
            def __init__(self, inner, expected_dev):
                self._inner = inner
                self._expected_dev = expected_dev

            def to(self, device=None, dtype=None):
                assert str(device) == str(self._expected_dev)
                return self._inner.to(dtype=dtype)

        m = _MockLoRAModel(d_in=16, d_out=12, r=4)
        curr = extract_lora_matrices(m)
        with torch.no_grad():
            m.l1.lora_B["default"].weight.add_(0.25)
        nxt = extract_lora_matrices(m)
        prev_wrapped = {
            k: {
                "A": _FakeTensorTo(v["A"].to(torch.bfloat16), nxt[k]["A"].device),
                "B": _FakeTensorTo(v["B"].to(torch.bfloat16), nxt[k]["B"].device),
                "scaling": v["scaling"],
            }
            for k, v in curr.items()
        }
        diff = compute_diff_svd(nxt, prev_wrapped)
        assert diff["l1"]["S"].shape[0] <= 8
        if torch.cuda.is_available():
            curr_gpu = {
                k: {"A": v["A"].cuda(), "B": v["B"].cuda(), "scaling": v["scaling"]}
                for k, v in nxt.items()
            }
            prev_cpu = {
                k: {"A": v["A"].cpu(), "B": v["B"].cpu(), "scaling": v["scaling"]}
                for k, v in curr.items()
            }
            diff_gpu = compute_diff_svd(curr_gpu, prev_cpu)
            assert diff_gpu["l1"]["S"].is_cuda

    def test_spectral_balance_preserves_shapes_norm_and_filters_target_layers(self):
        model = _MockLoRAModel(d_in=32, d_out=24, r=4)
        before_l2 = (model.l2.lora_B["default"].weight @ model.l2.lora_A["default"].weight).clone()

        stats = spectral_balance(model, target_layers=["l1"])
        assert set(stats.keys()) == {"l1"}
        assert model.l1.lora_A["default"].weight.shape == (4, 32)
        assert model.l1.lora_B["default"].weight.shape == (24, 4)
        assert stats["l1"]["sir_after"] == pytest.approx(1.0, abs=1e-4)
        assert stats["l1"]["norm_after"] == pytest.approx(stats["l1"]["norm_before"], rel=1e-4)

        # l2 must remain untouched
        after_l2 = model.l2.lora_B["default"].weight @ model.l2.lora_A["default"].weight
        assert torch.allclose(before_l2, after_l2)

    def test_spectral_regularizer_properties(self):
        reg = SpectralRegularizer(lambda_spec=1.0)
        # Zero B -> zero loss, zero grad, no NaN
        A = torch.randn(4, 16, requires_grad=True)
        B_zero = torch.zeros(24, 4, requires_grad=True)
        l0 = reg.compute_loss({"l1": {"A": A, "B": B_zero}}, device="cpu")
        assert l0.item() == 0.0
        l0.backward()
        assert torch.isfinite(B_zero.grad).all() and torch.isfinite(A.grad).all()

        # Balanced singular values (orthogonal columns/rows) -> near zero loss
        U, _ = torch.linalg.qr(torch.randn(24, 4))
        V, _ = torch.linalg.qr(torch.randn(16, 4))
        l_bal = reg.compute_loss({"l1": {"A": V.T, "B": U}}, device="cpu")
        assert l_bal.item() < 1e-4

        # Rank-1 imbalanced -> high positive loss
        B_col = torch.zeros(24, 4)
        B_col[:, 0] = torch.randn(24)
        A_row = torch.zeros(4, 16)
        A_row[0, :] = torch.randn(16)
        l_imb = reg.compute_loss({"l1": {"A": A_row, "B": B_col}}, device="cpu")
        assert l_imb.item() > 0.7

    def test_merge_and_reset_lora_preserves_forward_exactly(self):
        model = _MockLoRAModel(d_in=32, d_out=24, r=4)
        x = torch.randn(5, 32)
        y_before = model(x).detach()
        merge_and_reset_lora(model)
        y_after = model(x).detach()
        assert torch.allclose(y_before, y_after, atol=1e-5)
        assert torch.allclose(model.l1.lora_B["default"].weight, torch.zeros(24, 4))
