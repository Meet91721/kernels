import pytest
import torch
from kernels.pytorch_kernels.w01_refs import ref_silu_mul, ref_row_softmax, ref_vector_add, ref_rmsnorm
from kernels.triton_kernels.silu_mul import triton_silu_func
from kernels.triton_kernels.softmax import triton_softmax_func
from kernels.triton_kernels.vector_add import triton_add
from kernels.triton_kernels.rms_norm import triton_rmsnorm_func


TOLS = {
    torch.float32: (1e-5, 1e-5),
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1e-2, 1e-2)
}

DTYPES = [torch.float32, torch.float16, torch.bfloat16]

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    [(1,), (7,), (1025,), (1, 1), (7, 127), (33, 1025), (128, 2304), (512, 4096)],
)
def test_silu_mul_contiguous(shape, dtype):
    a = torch.randn(shape, device="cuda", dtype=dtype)
    b = torch.randn(shape, device="cuda", dtype=dtype)

    out = triton_silu_func(a, b)
    ref = ref_silu_mul(a, b)

    assert out.shape == a.shape and out.dtype == a.dtype
    atol, rtol = TOLS[dtype]
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(33, 2048), (128, 2304)])
def test_silu_mul_non_contiguous(shape, dtype):
    atol, rtol = TOLS[dtype]

    # Case 1: SwiGLU chunk(2, dim=-1) -> stride(-1) == 1, stride(0) == 2 * D
    gate_up = torch.randn(shape[0], shape[1] * 2, device="cuda", dtype=dtype)
    a, b = gate_up.chunk(2, dim=-1)
    assert not a.is_contiguous() and a.stride(-1) == 1
    torch.testing.assert_close(triton_silu_func(a, b), ref_silu_mul(a, b), atol=atol, rtol=rtol)

    # Case 2: Row-strided slice -> stride(-1) == 1, stride(0) == 2 * D
    a2 = torch.randn(shape[0] * 2, shape[1], device="cuda", dtype=dtype)[::2, :]
    b2 = torch.randn(shape[0] * 2, shape[1], device="cuda", dtype=dtype)[::2, :]
    torch.testing.assert_close(triton_silu_func(a2, b2), ref_silu_mul(a2, b2), atol=atol, rtol=rtol)

    # Case 3: Col-strided slice -> stride(-1) == 2 (hits .contiguous() fallback)
    a3 = torch.randn(shape[0], shape[1] * 2, device="cuda", dtype=dtype)[:, ::2]
    b3 = torch.randn(shape[0], shape[1] * 2, device="cuda", dtype=dtype)[:, ::2]
    torch.testing.assert_close(triton_silu_func(a3, b3), ref_silu_mul(a3, b3), atol=atol, rtol=rtol)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    [(1, 1), (1, 7), (7, 127), (16, 1023), (32, 1024), (33, 1025), (128, 2304), (64, 5120)]
)
def test_softmax_contiguous(shape, dtype):
    a = torch.randn(shape, device="cuda", dtype=dtype)

    out = triton_softmax_func(a)
    ref = ref_row_softmax(a)

    assert out.dtype == a.dtype
    atol, rtol = TOLS[dtype]
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(33, 2048), (128, 2304)])
def test_softmax_non_contiguous(shape, dtype):
    atol, rtol = TOLS[dtype]

    # Case 1: Column slice -> stride(-1) == 1, stride(0) == 2 * D
    a = torch.randn(shape[0], shape[1] * 2, device="cuda", dtype=dtype)[:, : shape[1]]
    assert not a.is_contiguous() and a.stride(-1) == 1
    torch.testing.assert_close(triton_softmax_func(a), ref_row_softmax(a), atol=atol, rtol=rtol)

    # Case 2: Row-strided slice -> stride(-1) == 1, stride(0) == 2 * D
    a2 = torch.randn(shape[0] * 2, shape[1], device="cuda", dtype=dtype)[::2, :]
    assert not a2.is_contiguous() and a2.stride(-1) == 1
    torch.testing.assert_close(triton_softmax_func(a2), ref_row_softmax(a2), atol=atol, rtol=rtol)

    # Case 3: Col-strided slice -> stride(-1) == 2 (hits .contiguous() fallback)
    a3 = torch.randn(shape[0], shape[1] * 2, device="cuda", dtype=dtype)[:, ::2]
    assert not a3.is_contiguous() and a3.stride(-1) == 2
    torch.testing.assert_close(triton_softmax_func(a3), ref_row_softmax(a3), atol=atol, rtol=rtol)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    [(1, ), (7, ), (1023, ), (1024, ), (1025, ), (65537, ), (1000003, )]
)
def test_vector_add(shape, dtype):
    a = torch.randn(shape, device="cuda", dtype=dtype)
    b = torch.randn(shape, device="cuda", dtype=dtype)

    out = triton_add(a, b)
    ref = ref_vector_add(a, b)

    assert out.shape == a.shape and out.dtype == a.dtype
    atol, rtol = TOLS[dtype]
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    [(1,64), (7,127), (33,768), (33,1025), (128,2304), (512,2048), (64,5120)]
)
def test_rms_norm(shape, dtype):
    a = torch.randn(shape, device="cuda", dtype=dtype)
    w = torch.randn((shape[1]), device="cuda", dtype=dtype)

    out = triton_rmsnorm_func(a, w)
    ref = ref_rmsnorm(a, w)

    assert out.shape == a.shape and out.dtype == a.dtype
    atol, rtol = TOLS[dtype]
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    [(1,64), (7,127), (33,768), (33,1025), (128,2304), (512,2048), (64,5120)]
)
def test_rms_non_contiguous(shape, dtype):
    atol, rtol = TOLS[dtype]

    # Case 1: Column slice -> stride(-1) == 1, stride(0) == 2 * D
    a = torch.randn(shape[0], shape[1] * 2, device="cuda", dtype=dtype)[:, : shape[1]]
    w = torch.randn((shape[1]), device="cuda", dtype=dtype)
    assert (shape[0] != 1 and not a.is_contiguous()) and a.stride(-1) == 1
    torch.testing.assert_close(triton_rmsnorm_func(a, w), ref_rmsnorm(a, w), atol=atol, rtol=rtol)

    # Case 2: Row-strided slice -> stride(-1) == 1, stride(0) == 2 * D
    a2 = torch.randn(shape[0] * 2, shape[1], device="cuda", dtype=dtype)[::2, :]
    w = torch.randn((shape[1]), device="cuda", dtype=dtype)
    assert not a2.is_contiguous() and a2.stride(-1) == 1
    torch.testing.assert_close(triton_rmsnorm_func(a, w), ref_rmsnorm(a, w), atol=atol, rtol=rtol)

    # Case 3: Col-strided slice -> stride(-1) == 2 (hits .contiguous() fallback)
    a3 = torch.randn(shape[0], shape[1] * 2, device="cuda", dtype=dtype)[:, ::2]
    w = torch.randn((shape[1]), device="cuda", dtype=dtype)
    assert not a3.is_contiguous() and a3.stride(-1) == 2
    torch.testing.assert_close(triton_rmsnorm_func(a3, w), ref_rmsnorm(a3, w), atol=atol, rtol=rtol)
