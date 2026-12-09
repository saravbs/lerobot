"""INT8-weight, original-activation-dtype linear layer for CUDA inference.

Weights remain packed as signed INT8. The Triton kernel converts only each
weight tile to the activation dtype before the dot product; it never creates a
full-precision copy of a quantized layer or model.
"""

from __future__ import annotations

import torch
from torch import nn

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - checked when the backend is invoked
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _int8_weight_only_gemm(
        X,
        QW,
        SCALES,
        BIAS,
        Y,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)

        for block in range(tl.cdiv(K, BK)):
            kk = block * BK + rk
            a = tl.load(
                X + rm[:, None] * K + kk[None, :],
                (rm[:, None] < M) & (kk[None, :] < K),
                other=0,
            )
            qw = tl.load(
                QW + rn[:, None] * K + kk[None, :],
                (rn[:, None] < N) & (kk[None, :] < K),
                other=0,
            )
            scale = tl.load(SCALES + rn, rn < N, other=0).to(tl.float32)

            # Dequantize just this tile, in registers/shared execution state.
            # Input dtype is preserved and controls the dot-product dtype.
            w = (qw.to(tl.float32) * scale[:, None]).to(X.dtype.element_ty)
            if X.dtype.element_ty == tl.float32:
                acc += tl.dot(a, tl.trans(w), input_precision="ieee")
            else:
                acc += tl.dot(a, tl.trans(w))

        if HAS_BIAS:
            bias = tl.load(BIAS + rn, rn < N, other=0).to(tl.float32)
            acc += bias[None, :]

        out = acc.to(Y.dtype.element_ty)
        tl.store(Y + rm[:, None] * N + rn[None, :], out, (rm[:, None] < M) & (rn[None, :] < N))


class WeightOnlyInt8Linear(nn.Module):
    """Linear module with INT8 per-output-channel weights and float activations."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None = None,
        compute_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if qweight.dtype != torch.int8:
            raise TypeError(f"Expected int8 qweight, got {qweight.dtype}")
        if tuple(qweight.shape) != (out_features, in_features):
            raise ValueError(f"Unexpected weight shape {tuple(qweight.shape)}")
        if scales.numel() != out_features:
            raise ValueError("Expected one symmetric quantization scale per output channel")

        self.in_features = in_features
        self.out_features = out_features
        self.compute_dtype = compute_dtype or (bias.dtype if bias is not None else torch.float32)
        if self.compute_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(f"Unsupported Linear compute dtype {self.compute_dtype}")
        self.register_buffer("qweight", qweight.contiguous())
        self.register_buffer("scales", scales.reshape(out_features).float().contiguous())
        if bias is None:
            self.register_buffer("bias", None)
        else:
            self.register_buffer("bias", bias.detach().contiguous())

    @property
    def weight(self) -> torch.Tensor:
        """Metadata-only weight view for code that inspects ``weight.dtype``.

        SmolVLA's attention code reads ``q_proj.weight.dtype`` before calling
        the module. This unmaterialized meta tensor supplies shape/dtype only;
        quantized values remain in ``qweight`` and are never dequantized here.
        """
        return torch.empty(
            (self.out_features, self.in_features),
            dtype=self.compute_dtype,
            device="meta",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if triton is None:
            raise RuntimeError("Triton is required for INT8 weight-only inference; no fallback is used.")
        if x.device.type != "cuda":
            raise RuntimeError("INT8 weight-only backend requires a CUDA device.")
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(f"Unsupported activation dtype {x.dtype}; activations are not recast.")
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected input width {self.in_features}, got {x.shape[-1]}")

        input_shape = x.shape
        x2d = x.reshape(-1, self.in_features).contiguous()
        m = x2d.shape[0]
        y = torch.empty((m, self.out_features), dtype=x.dtype, device=x.device)
        bias = self.bias
        if bias is None:
            bias = torch.empty((0,), dtype=x.dtype, device=x.device)

        bm, bn, bk = 16, 32, 32
        _int8_weight_only_gemm[(triton.cdiv(m, bm), triton.cdiv(self.out_features, bn))](
            x2d,
            self.qweight,
            self.scales,
            bias,
            y,
            m,
            self.out_features,
            self.in_features,
            self.bias is not None,
            bm,
            bn,
            bk,
            num_warps=4,
        )
        return y.reshape(*input_shape[:-1], self.out_features)
