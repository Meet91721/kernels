import pytest
import torch
from kernels.pytorch_kernels.w03_refs import ref_matmul
from kernels.triton_kernels.matmul import triton_matmul_func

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
