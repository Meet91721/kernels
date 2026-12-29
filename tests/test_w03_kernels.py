import pytest
import torch
from kernels.pytorch_kernels.w03_refs import ref_matmul, ref_matmul_swiglu
from kernels.triton_kernels.matmul import triton_matmul_func
from kernels.triton_kernels.matmul_swizzled import triton_matmul_swizzled_func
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
    scale = D ** -0.5
    X = torch.randn((M, D), device="cuda", dtype=dtype)
    Wgate = torch.randn((D, D_FF), device="cuda", dtype=dtype) * scale
    Wup = torch.randn((D, D_FF), device="cuda", dtype=dtype) * scale


    # never knew scale is so intelligently engineered:
    # Basically this test will fail on high D because the error will keep getting accumulated and it scales at a rate of D**2.
    # All that we are doing in matmul is that: summation (0, D) -> xi * wi
    # if the error per element is give by : var(xi)
    # Explain in this way:
    # 1. How is the error accumulated/scaled with the operations?
    # 2. How to make the output error constant / how to choose the scaling factor?
    # Think of it like this:
    # both of the X and the Wgate comes from the normal distribution: N(0, 1)
    # which means that every element of their resultant matmul is made up using:
    # summation over D xi * wgatei
    # This will have variance of D
    # Let us rewrite the formula as:
    # swiglu = silu(g) * u
    # where silu(g) = g * sigmoid(g)
    # where g = X @ Wgate and u = x @ Wup
    # Now for a bigger values of g, sigmoid(g) becomes ~1
    # which means that silu(g) becomes ~g
    # this means that swiglu ~= g * u
    # So finally we have to find the error of the hadamard product of 2 different matmuls
    # Since all X, Wgate, Wup are made up from the normal random distributions; they can be represented as N(0, 1)
    # Now, each element of g or u is made of summation over D of Xi * Wi
    # The output belongs to this distribution: N(0, D)
    # Now suppose D = 2048
    # The standard deviation of the matmul becomes: sqrt(D) ~45
    # Around 2.2 * std dev = 100
    # 2.2 of standard deviation represents around 1.4% of the entries. For a matrix of shape 2048x6144 this comes to around 1.76M elements
    # So ~100 can be considered as a very common value in this test
    # now let us calculate the error that we can get from u:
    # The number 45 lies between 32(2^5) and 64(2^6)
    # Now to calculate the ULP in this range for FP32, we can do the following:
    # 2**(5-23) = 3.8 * (10**-6)
    # so the error after 2048 additions will become: sqrt(2048) * 1ULP = 45 * 3.8 * (10**-6) ~ 10 ** -4
    # Now the swiglu is calculated as: g * u
    # Therefore delta swiglu is calculated as : |g| * delta(u) + |u| * delta(g)
    # |g| * delta(u) can be equal to 100 * (10**-4) ~ (10 ** -2) and this is bigger than 10**-3 and thus our tests fails.
    # We now know that the errors in here increases linearly with the D, so somehow we will have to make it constant.
    # First let us write the variance of the matmul:
    # variance of i,j the element in the matmul can be calculated by:
    # var(sum over D xi*wi) = sum over D(var(x) * var(w)) = D * 1 * 1
    # Now if we scale the w by c then the var(w) becomes c**2
    # var(sum over D xi*wi) = D * 1 * (c**2)
    # To make it constant:
    # D * (c ** 2) = 1
    # c = 1 / sqrt(D)
    # !!!!!!!!


    out = triton_swiglu_func(X, Wgate, Wup)
    ref = ref_matmul_swiglu(X, Wgate, Wup)

    atol, rtol = TOLS[dtype]
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    [(1, 64, 128), (7, 127, 255), (33, 513, 1025), (128, 2048, 6144), (512, 2048, 8192)]
)
def test_swiglu_non_contiguous(shape, dtype):
    M, D, D_FF = shape
    scale = D ** -0.5
    atol, rtol = TOLS[dtype]

    # Case 1: Transposed weights (NT layout, e.g. X @ W.T -> stride == (1, D))
    X = torch.randn((M, D), device="cuda", dtype=dtype)
    Wgate_t = (torch.randn((D_FF, D), device="cuda", dtype=dtype) * scale).T
    Wup_t = (torch.randn((D_FF, D), device="cuda", dtype=dtype) * scale).T
    assert not Wgate_t.is_contiguous() and Wgate_t.stride() == (1, D)
    assert not Wup_t.is_contiguous() and Wup_t.stride() == (1, D)
    out = triton_swiglu_func(X, Wgate_t, Wup_t)
    assert out.shape == (M, D_FF) and out.dtype == dtype
    torch.testing.assert_close(out, ref_matmul_swiglu(X, Wgate_t, Wup_t), atol=atol, rtol=rtol)

    # Case 2: Asymmetric weight layouts (Wgate transposed, Wup contiguous)
    Wup_c = torch.randn((D, D_FF), device="cuda", dtype=dtype) * scale
    out_asym = triton_swiglu_func(X, Wgate_t, Wup_c)
    assert out_asym.shape == (M, D_FF) and out_asym.dtype == dtype
    torch.testing.assert_close(out_asym, ref_matmul_swiglu(X, Wgate_t, Wup_c), atol=atol, rtol=rtol)
    del Wup_c

    # Case 3: Transposed X with transposed weights (all transposed)
    X_t = torch.randn((D, M), device="cuda", dtype=dtype).T
    if M > 1:
        assert not X_t.is_contiguous() and X_t.stride() == (1, M)
    out_ttt = triton_swiglu_func(X_t, Wgate_t, Wup_t)
    assert out_ttt.shape == (M, D_FF) and out_ttt.dtype == dtype
    torch.testing.assert_close(out_ttt, ref_matmul_swiglu(X_t, Wgate_t, Wup_t), atol=atol, rtol=rtol)
    del X_t, Wgate_t, Wup_t

    # Case 4: Fused gate+up weight matrix chunked along dim=-1 -> stride == (2 * D_FF, 1)
    W_gate_up = torch.randn((D, 2 * D_FF), device="cuda", dtype=dtype) * scale
    Wg_chunk, Wu_chunk = W_gate_up.chunk(2, dim=-1)
    assert not Wg_chunk.is_contiguous() and Wg_chunk.stride() == (2 * D_FF, 1)
    assert not Wu_chunk.is_contiguous() and Wu_chunk.stride() == (2 * D_FF, 1)
    out_chunk = triton_swiglu_func(X, Wg_chunk, Wu_chunk)
    assert out_chunk.shape == (M, D_FF) and out_chunk.dtype == dtype
    torch.testing.assert_close(out_chunk, ref_matmul_swiglu(X, Wg_chunk, Wu_chunk), atol=atol, rtol=rtol)
    del X, W_gate_up, Wg_chunk, Wu_chunk

    # Case 5: Outer-strided views with distinct strides per input
    X_slice = torch.randn((M, D * 2), device="cuda", dtype=dtype)[:, :D]
    Wg_slice = (torch.randn((D * 2, D_FF), device="cuda", dtype=dtype) * scale)[::2, :]
    Wu_slice = (torch.randn((D, D_FF * 3), device="cuda", dtype=dtype) * scale)[:, :D_FF]
    assert X_slice.stride() == (2 * D, 1)
    assert not Wg_slice.is_contiguous() and Wg_slice.stride() == (2 * D_FF, 1)
    assert not Wu_slice.is_contiguous() and Wu_slice.stride() == (3 * D_FF, 1)
    out_slice = triton_swiglu_func(X_slice, Wg_slice, Wu_slice)
    assert out_slice.shape == (M, D_FF) and out_slice.dtype == dtype
    torch.testing.assert_close(out_slice, ref_matmul_swiglu(X_slice, Wg_slice, Wu_slice), atol=atol, rtol=rtol)
    del X_slice, Wg_slice, Wu_slice

    # Case 6: Strided along both dims (inner stride == 2)
    X_strided = torch.randn((M * 2, D * 2), device="cuda", dtype=dtype)[::2, ::2]
    Wg_strided = (torch.randn((D * 2, D_FF * 2), device="cuda", dtype=dtype) * scale)[::2, ::2]
    Wu_strided = (torch.randn((D * 2, D_FF * 2), device="cuda", dtype=dtype) * scale)[::2, ::2]
    assert not X_strided.is_contiguous() and X_strided.stride() == (4 * D, 2)
    assert not Wg_strided.is_contiguous() and Wg_strided.stride() == (4 * D_FF, 2)
    assert not Wu_strided.is_contiguous() and Wu_strided.stride() == (4 * D_FF, 2)
    out_strided = triton_swiglu_func(X_strided, Wg_strided, Wu_strided)
    assert out_strided.shape == (M, D_FF) and out_strided.dtype == dtype
    torch.testing.assert_close(out_strided, ref_matmul_swiglu(X_strided, Wg_strided, Wu_strided), atol=atol, rtol=rtol)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    [
        (1, 128, 128),
        (7, 65, 129),
        (33, 255, 513),
        (128, 2048, 2048),
        (129, 255, 513),
        (321, 513, 255),
        (512, 2048, 6144),
        (577, 128, 128),
        (1024, 4096, 1024),
    ],
)
def test_matmul_swizzled_contiguous(shape, dtype):
    scale = shape[1] ** -0.5
    a = torch.randn(size=(shape[0], shape[1]), device="cuda", dtype=dtype)
    b = torch.randn((shape[1], shape[2]), device="cuda", dtype=dtype) * scale

    out = triton_matmul_swizzled_func(a, b)
    ref = ref_matmul(a, b)

    atol, rtol = TOLS[dtype]
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    [
        (1, 128, 128),
        (7, 65, 129),
        (33, 255, 513),
        (128, 2048, 2048),
        (129, 255, 513),
        (321, 513, 255),
        (512, 2048, 6144),
        (577, 128, 128),
        (1024, 4096, 1024),
    ],
)
def test_matmul_swizzled_non_contiguous(shape, dtype):
    M, K, N = shape
    atol, rtol = TOLS[dtype]
    scale = shape[1] ** -0.5

    # Case 1: Transposed B (NT layout, e.g. X @ W.T -> b.stride == (1, K))
    a = torch.randn((M, K), device="cuda", dtype=dtype)
    b_t = (torch.randn((N, K), device="cuda", dtype=dtype) * scale).T
    assert not b_t.is_contiguous() and b_t.stride() == (1, K)
    out = triton_matmul_swizzled_func(a, b_t)
    assert out.shape == (M, N) and out.dtype == dtype
    torch.testing.assert_close(out, ref_matmul(a, b_t), atol=atol, rtol=rtol)

    # Case 2: Transposed A (TN) and both transposed (TT)
    a_t = torch.randn((K, M), device="cuda", dtype=dtype).T
    b = torch.randn((K, N), device="cuda", dtype=dtype) * scale
    if M > 1:
        assert not a_t.is_contiguous() and a_t.stride() == (1, M)
    out_tn = triton_matmul_swizzled_func(a_t, b)
    assert out_tn.shape == (M, N) and out_tn.dtype == dtype
    torch.testing.assert_close(out_tn, ref_matmul(a_t, b), atol=atol, rtol=rtol)

    out_tt = triton_matmul_swizzled_func(a_t, b_t)
    assert out_tt.shape == (M, N) and out_tt.dtype == dtype
    torch.testing.assert_close(out_tt, ref_matmul(a_t, b_t), atol=atol, rtol=rtol)

    # Case 3: Outer-strided views (column slice on A, row-strided slice on B)
    a_slice = torch.randn((M, K * 2), device="cuda", dtype=dtype)[:, :K]
    b_slice = (torch.randn((K * 2, N), device="cuda", dtype=dtype) * scale)[::2, :]
    assert a_slice.stride() == (2 * K, 1)
    assert not b_slice.is_contiguous() and b_slice.stride() == (2 * N, 1)
    out_slice = triton_matmul_swizzled_func(a_slice, b_slice)
    assert out_slice.shape == (M, N) and out_slice.dtype == dtype
    torch.testing.assert_close(out_slice, ref_matmul(a_slice, b_slice), atol=atol, rtol=rtol)

    # Case 4: Strided along both dims on A and B (inner stride == 2)
    a_strided = torch.randn((M * 2, K * 2), device="cuda", dtype=dtype)[::2, ::2]
    b_strided = (torch.randn((K * 2, N * 2), device="cuda", dtype=dtype) * scale)[::2, ::2]
    assert not a_strided.is_contiguous() and a_strided.stride() == (4 * K, 2)
    assert not b_strided.is_contiguous() and b_strided.stride() == (4 * N, 2)
    out_strided = triton_matmul_swizzled_func(a_strided, b_strided)
    assert out_strided.shape == (M, N) and out_strided.dtype == dtype
    torch.testing.assert_close(out_strided, ref_matmul(a_strided, b_strided), atol=atol, rtol=rtol)
