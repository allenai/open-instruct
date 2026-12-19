"""Regression test for distillkit quantize_naive 1-bit sign threshold, zero rows, and fp16 scale underflow."""

import torch

from open_instruct.distillkit.compression.monotonic_logprobs import dequantize, quantize_naive


def test_quantize_naive_1bit_sign_zero_row_and_fp16_scale_underflow():
    """quantize_naive must map positive values to +scale in 1-bit, preserve zero rows, and avoid /0 NaN."""
    # 1. 1-bit bipolar sign threshold must be 0.0 (not +0.5 * scale)
    vals = torch.tensor([[1.0, 0.25, -0.25, -1.0]])
    scale, q, _ = quantize_naive(vals, element_bits=1, scale_dtype=torch.float32)
    dq = dequantize(q, scale, 1)
    torch.testing.assert_close(dq, torch.tensor([[1.0, 1.0, -1.0, -1.0]]))

    # 2. All-zero row in 1-bit must dequantize to 0.0 (not -1.0)
    z = torch.zeros((1, 3))
    scale_z, q_z, _ = quantize_naive(z, element_bits=1, scale_dtype=torch.float32)
    torch.testing.assert_close(dequantize(q_z, scale_z, 1), z)

    # 3. Sub-fp16 scale underflow must not divide by 0 -> NaN -> int64 min overflow
    tiny = torch.tensor([[0.0, 1e-9, -1e-9]])
    scale_t, q_t, _ = quantize_naive(tiny, element_bits=4, scale_dtype=torch.float16)
    assert (q_t >= 0).all() and (q_t <= 15).all()
    dq_t = dequantize(q_t, scale_t, 4)
    assert torch.isfinite(dq_t).all()
    torch.testing.assert_close(dq_t, torch.zeros_like(tiny))
