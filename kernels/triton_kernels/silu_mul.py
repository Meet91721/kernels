import triton, torch
import triton.language as tl
import torch.nn.functional as F
from kernels.helpers.bench import do_bench, get_gpu_mem_specs
from kernels.pytorch_kernels.w01_refs import ref_silu_mul

@triton.jit()
def triton_silu_old(a_ptr, b_ptr, a_row_stride, b_row_stride, out_row_stride, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    a = tl.load(a_ptr + offset, mask=mask).to(tl.float32)
    b = tl.load(b_ptr + offset, mask=mask).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-a))
    out = a * sigmoid * b
    tl.store(out_ptr + offset, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit()
def triton_silu(a_ptr, b_ptr, a_row_stride, b_row_stride, out_row_stride, out_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    block_id_i = tl.program_id(axis=0) * B0
    block_id_j = tl.program_id(axis=1) * B1
    row_offset = block_id_i + tl.arange(0, B0)[:, None]
    col_offset = block_id_j + tl.arange(0, B1)[None, :]
    mask_row = row_offset < N0
    mask_col = col_offset < N1

    rng_a = row_offset * a_row_stride + col_offset
    rng_b = row_offset * b_row_stride + col_offset
    a = tl.load(a_ptr + rng_a, mask=mask_row & mask_col, other=0.).to(tl.float32)
    b = tl.load(b_ptr + rng_b, mask=mask_row & mask_col, other=0.).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-a))
    out = a * sigmoid * b
    rng_out = row_offset * out_row_stride + col_offset
    tl.store(out_ptr + rng_out, out.to(out_ptr.dtype.element_ty), mask=mask_row & mask_col)

def triton_silu_func(a:torch.Tensor, b:torch.Tensor):
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.ndim == 1:
        a = a.unsqueeze(0)
        b = b.unsqueeze(0)
    if a.stride(-1) != 1:
        a = a.contiguous()
    if b.stride(-1) != 1:
        b = b.contiguous()
    out = torch.empty_like(a)
    n_rows, n_cols = a.shape
    n_elements = a.numel()
    grid = lambda meta: (triton.cdiv(n_rows, meta['B0']), triton.cdiv(n_cols, meta['B1']),)
    triton_silu[grid](a, b, a.stride(0), b.stride(0), out.stride(0), out, n_rows, n_cols, 32, 512)
    return out

if __name__ == "__main__":
    gpu_info = get_gpu_mem_specs()
    device = torch.device('cuda')
    dtypes = [torch.float16, torch.float32]
    M = [1, 7, 33, 128, 512, 2048, 4096]
    D = [1, 7, 127, 768, 1023, 1024, 1025, 2048, 2304, 4096, 5120]
    for dtype in dtypes:
        for m in M:
            for d in D:
                shape = (m,d)
                a = torch.randn((shape), device=device, dtype=dtype)
                b = torch.randn((shape), device=device, dtype=dtype)
                output_triton = triton_silu_func(a, b)
                output_torch = F.silu(a) * b
                print((output_triton - output_torch).abs().max())
    M = 4096
    D = [2048, 2304, 4096, 5120, 8192]
    for dtype in dtypes:
        for d in D:
            shape = (M, d)
            a = torch.randn((shape), device=device, dtype=dtype)
            b = torch.randn((shape), device=device, dtype=dtype)
            total_bytes = a.numel() * 3 * a.element_size()
            for name, fn in [
                ("naive.silu_mul", lambda: ref_silu_mul(a, b)),
                ("torch.silu_mul", lambda: F.silu(a) * b),
                ("triton_silu_mul", lambda: triton_silu_func(a, b)),
            ]:
                ms, gbps, pct = do_bench(fn, total_bytes, gpu_info["peak_bw_gbps"])
                print(f"{str((shape)):<14} | {name:<15} | {ms:8.4f} | {gbps:8.2f} | {pct:6.1f}%")
            print("-" * 64)


    print("==" * 64)
    print("Checking with non contiguous cases")
    for d in D:
        shape = (M, d)
        a = torch.randn((shape), device=device, dtype=dtype)
        b = torch.randn((shape), device=device, dtype=dtype)
        a = a[::2, :]
        b = b[::2, :]
        output_triton = triton_silu_func(a, b)
        output_torch = F.silu(a) * b
        print((output_triton - output_torch).abs().max())
        a = torch.randn((shape), device=device, dtype=dtype)
        b = torch.randn((shape), device=device, dtype=dtype)
        a = a[:, ::2]
        b = b[:, ::2]
        output_triton = triton_silu_func(a, b)
        output_torch = F.silu(a) * b
        print((output_triton - output_torch).abs().max())