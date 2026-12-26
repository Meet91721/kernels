import triton, torch
import triton.language as tl
import torch.nn.functional as F
from kernels.helpers.bench import do_bench, get_gpu_mem_specs
from kernels.pytorch_kernels.w01_refs import ref_silu_mul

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
    single_dim = (a.ndim == 1)
    if single_dim:
        a = a.unsqueeze(0)
        b = b.unsqueeze(0)
    if a.stride(-1) != 1:
        a = a.contiguous()
    if b.stride(-1) != 1:
        b = b.contiguous()
    out = torch.empty(a.shape, device=a.device, dtype=a.dtype)
    n_rows, n_cols = a.shape
    grid = lambda meta: (triton.cdiv(n_rows, meta['B0']), triton.cdiv(n_cols, meta['B1']),)
    triton_silu[grid](a, b, a.stride(0), b.stride(0), out.stride(0), out, n_rows, n_cols, B0=1, B1=2048)
    return out.squeeze(0) if single_dim else out

if __name__ == "__main__":
    gpu_info = get_gpu_mem_specs()
    device = torch.device('cuda')
    dtypes = [torch.float16, torch.float32, torch.bfloat16]
    M = 4096
    D = [2048, 2304, 4096, 5120, 6144, 8192]
    header = f"{'Shape':<14} | {'Kernel':<15} | {'ms':>8} | {'GB/s':>8} | {'Peak %':>7}"
    sep = "-" * len(header)
    for dtype in dtypes:
        print(f"\n=== {dtype} ({gpu_info['name']}, Peak: {gpu_info['peak_bw_gbps']:.1f} GB/s) ===")
        print(header)
        print(sep)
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
            print(sep)