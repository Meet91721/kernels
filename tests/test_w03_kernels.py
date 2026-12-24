import pytest
import torch
from kernels.pytorch_kernels.w03_refs import ref_matmul, ref_matmul_swiglu
from kernels.triton_kernels.matmul import triton_matmul_func
from kernels.triton_kernels.swiglu import triton_swiglu_func

TOLS = {
    torch.float32: (1e-3, 1e-3),
    torch.float16: (5e-2, 1e-2),
    torch.bfloat16: (1e-1, 2e-2)
}

DTYPES = [torch.float32, torch.float16, torch.bfloat16]

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    [(1, 128, 128), (7, 65, 129), (33, 255, 513), (128, 2048, 2048), (512, 2048, 6144), (1024, 4096, 1024)]
)
def test_matmul_contiguous(shape, dtype):
    a = torch.randn(size=(shape[0], shape[1]), device="cuda", dtype=dtype)
    b = torch.randn((shape[1], shape[2]), device="cuda", dtype=dtype)

    out = triton_matmul_func(a, b)
    ref = ref_matmul(a, b)

    atol, rtol = TOLS[dtype]
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    [(1, 128, 128), (7, 65, 129), (33, 255, 513), (128, 2048, 2048), (512, 2048, 6144), (1024, 4096, 1024)]
)
def test_matmul_non_contiguous(shape, dtype):
    M, K, N = shape
    atol, rtol = TOLS[dtype]

    # Case 1: Transposed B (NT layout, e.g. X @ W.T -> b.stride == (1, K))
    a = torch.randn((M, K), device="cuda", dtype=dtype)
    b_t = torch.randn((N, K), device="cuda", dtype=dtype).T
    assert not b_t.is_contiguous() and b_t.stride() == (1, K)
    out = triton_matmul_func(a, b_t)
    assert out.shape == (M, N) and out.dtype == dtype
    torch.testing.assert_close(out, ref_matmul(a, b_t), atol=atol, rtol=rtol)

    # Case 2: Transposed A (TN) and both transposed (TT)
    a_t = torch.randn((K, M), device="cuda", dtype=dtype).T
    b = torch.randn((K, N), device="cuda", dtype=dtype)
    if M > 1:
        assert not a_t.is_contiguous() and a_t.stride() == (1, M)
    out_tn = triton_matmul_func(a_t, b)
    assert out_tn.shape == (M, N) and out_tn.dtype == dtype
    torch.testing.assert_close(out_tn, ref_matmul(a_t, b), atol=atol, rtol=rtol)

    out_tt = triton_matmul_func(a_t, b_t)
    assert out_tt.shape == (M, N) and out_tt.dtype == dtype
    torch.testing.assert_close(out_tt, ref_matmul(a_t, b_t), atol=atol, rtol=rtol)

    # Case 3: Outer-strided views (column slice on A, row-strided slice on B)
    a_slice = torch.randn((M, K * 2), device="cuda", dtype=dtype)[:, :K]
    b_slice = torch.randn((K * 2, N), device="cuda", dtype=dtype)[::2, :]
    assert a_slice.stride() == (2 * K, 1)
    assert not b_slice.is_contiguous() and b_slice.stride() == (2 * N, 1)
    out_slice = triton_matmul_func(a_slice, b_slice)
    assert out_slice.shape == (M, N) and out_slice.dtype == dtype
    torch.testing.assert_close(out_slice, ref_matmul(a_slice, b_slice), atol=atol, rtol=rtol)

    # Case 4: Strided along both dims on A and B (inner stride == 2)
    a_strided = torch.randn((M * 2, K * 2), device="cuda", dtype=dtype)[::2, ::2]
    b_strided = torch.randn((K * 2, N * 2), device="cuda", dtype=dtype)[::2, ::2]
    assert not a_strided.is_contiguous() and a_strided.stride() == (4 * K, 2)
    assert not b_strided.is_contiguous() and b_strided.stride() == (4 * N, 2)
    out_strided = triton_matmul_func(a_strided, b_strided)
    assert out_strided.shape == (M, N) and out_strided.dtype == dtype
    torch.testing.assert_close(out_strided, ref_matmul(a_strided, b_strided), atol=atol, rtol=rtol)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    [(1, 64, 128), (7, 127, 255), (33, 513, 1025), (128, 2048, 6144), (512, 2048, 8192)]
)
def test_swiglu_contiguous(shape, dtype):
    M, D, D_FF = shape
    # M, K, N
    X = torch.randn((M,D), device="cuda", dtype=dtype)
    Wgate = torch.randn((D,D_FF), device="cuda", dtype=dtype)
    Wup= torch.randn((D,D_FF), device="cuda", dtype=dtype)

    out = triton_swiglu_func(X, Wgate, Wup)
    ref = ref_matmul_swiglu(X, Wgate, Wup)

    atol, rtol = TOLS[dtype]
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)