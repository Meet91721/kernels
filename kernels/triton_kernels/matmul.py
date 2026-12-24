import torch
import triton
import triton.language as tl
from kernels.helpers.bench import do_bench, get_gpu_mem_specs
from kernels.pytorch_kernels.w03_refs import ref_matmul

# MxN = MxK @ KxN
@triton.jit
def triton_matmul(a_ptr, b_ptr, out_ptr, M, K, N, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_om, stride_on):
    pid_M = tl.program_id(axis=0)
    pid_N = tl.program_id(axis=1)

    offset_M = pid_M * BM + tl.arange(0, BM)[:, None]
    offset_N = pid_N * BN + tl.arange(0, BN)[None, :]

    mask_M = offset_M < M
    mask_N = offset_N < N

    k_arange = tl.arange(0, BK)

    out = tl.zeros((BM, BN), dtype=tl.float32)

    for k in range(0, K, BK):
        k_arange_new = k_arange + k
        mask_K = k_arange_new < K

        range_a = offset_M * stride_am + k_arange_new[None, :] * stride_ak
        range_b = offset_N * stride_bn + k_arange_new[:, None] * stride_bk

        a = tl.load(a_ptr + range_a, mask=mask_M & mask_K[None, :], other=0.)
        b = tl.load(b_ptr + range_b, mask=mask_K[:, None] & mask_N, other=0.)

        out = tl.dot(a, b, acc=out)

    out_range = offset_M * stride_om + offset_N * stride_on
    tl.store(out_ptr + out_range, out, mask=mask_M & mask_N)


def triton_matmul_func(a:torch.Tensor, b:torch.Tensor):
    M, K = a.shape
    K, N = b.shape
    BM, BK, BN = 64, 64, 32
    grid = lambda meta: (triton.cdiv(M, BM), triton.cdiv(N, BN),)
    out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    triton_matmul[grid](a, b, out, M, K, N, BM, BN, BK,
                        a.stride(1), a.stride(0), b.stride(1), b.stride(0),
                        out.stride(1), out.stride(0))
    return out


if __name__ == "__main__":
    M, K, N = 1024, 4096, 1024
    a = torch.randn((M, K), device="cuda", dtype=torch.float32)
    b = torch.randn((K, N), device="cuda", dtype=torch.float32)
    triton_out = triton_matmul_func(a, b)
    torch_out = a@b
    print((triton_out - torch_out).abs().max())
