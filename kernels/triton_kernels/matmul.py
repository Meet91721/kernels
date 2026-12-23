import torch
import triton
import triton.language as tl
from kernels.helpers.bench import do_bench, get_gpu_mem_specs
from kernels.pytorch_kernels.w03_refs import ref_matmul

# MxN = MxK @ KxN
@triton.jit
def triton_matmul(a_ptr, b_ptr, out_ptr, M, K, N, B0: tl.constexpr, B1: tl.constexpr, const_K: tl.constexpr):
    # i -> x, j -> y direction
    pid_a = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1)

    offset_a = pid_a * B0 + tl.arange(0, B0)[:, None]
    mask_a = offset_a < M
    offset_b = pid_b * B1 + tl.arange(0, B1)[None, :]
    mask_b = offset_b < N

    for i in range(0, K):
        inner_arange = tl.arange(0, const_K)
        inner_mask = inner_arange < K

        inner_arange_a = inner_arange[None, :]
        inner_mask_a = inner_mask[None, :]
        inner_arange_b = inner_arange[:, None]
        inner_mask_b = inner_mask[:, None]

        range_a = offset_a * K + inner_arange_a
        range_b = offset_b * K + inner_arange_b

        range_a = offset_a * K + i
        range_b = offset_b + i * K

        a = tl.load(a_ptr + range_a, mask=mask_a&inner_mask_a, other=0.)
        b = tl.load(b_ptr + range_b, mask=mask_b&inner_mask_b, other=0.)
        print(a)
        print(b)

        break


def triton_matmul_func(a, b):
    grid = lambda meta: (1, 1,)
    M, K = a.shape
    K, N = b.shape
    out = torch.empty((M, N))
    triton_matmul[grid](a, b, out, M, K, N, 2, 2, triton.next_power_of_2(K))


if __name__ == "__main__":
    a = torch.randn((2, 2), )
    b = torch.randn((2, 2), )
    triton_matmul_func(a, b)

    ...
