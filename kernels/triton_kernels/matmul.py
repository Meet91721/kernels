import torch
import triton
import triton.language as tl
from kernels.helpers.bench import do_bench, get_gpu_mem_specs
from kernels.pytorch_kernels.w03_refs import ref_matmul

# MxN = MxK @ KxN
@triton.jit
def triton_matmul(a_ptr, b_ptr, out_ptr, M, K, N, B0: tl.constexpr, B1: tl.constexpr):
    # i -> x, j -> y direction
    pid_a = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1)

    offset_a = pid_a * B0 + tl.arange(0, B0)[:, None]
    mask_a = offset_a < M
    offset_b = pid_b * B1 + tl.arange(0, B1)[None, :]
    mask_b = offset_b < N

    out = tl.zeros((B0, B1,), dtype=tl.float32)

    for i in range(0, K):
        range_a = offset_a * K + i
        range_b = offset_b + i * N

        a = tl.load(a_ptr + range_a, mask=mask_a, other=0.)
        b = tl.load(b_ptr + range_b, mask=mask_b, other=0.)

        out = out + a * b

    range_out = offset_a * N + offset_b
    tl.store(out_ptr + range_out, out.to(a_ptr.dtype.element_ty), mask=mask_a&mask_b)


def triton_matmul_func(a:torch.Tensor, b:torch.Tensor):
    M, K = a.shape
    K, N = b.shape
    BLOCK_SIZE = 128
    grid = lambda meta: (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE),)
    out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    triton_matmul[grid](a, b, out, M, K, N, BLOCK_SIZE, BLOCK_SIZE)
    return out


if __name__ == "__main__":
    M, K, N = 1024, 4096, 1024
    a = torch.randn((M, K), device="cuda", dtype=torch.float32)
    b = torch.randn((K, N), device="cuda", dtype=torch.float32)
    triton_out = triton_matmul_func(a, b)
    torch_out = a@b
    print((triton_out - torch_out).abs().max())
    