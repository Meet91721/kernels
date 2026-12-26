import torch, triton
import triton.language as tl
from kernels.helpers.bench import get_gpu_mem_specs, do_bench
from kernels.pytorch_kernels.w01_refs import ref_rmsnorm
import torch.nn.functional as F

@triton.jit()
def triton_rmsnorm(a_ptr, out_ptr, w_ptr, n_cols, in_row_stride, out_row_stride, BLOCK_SIZE: tl.constexpr, eps=1e-6):
    pid = tl.program_id(axis=0)
    in_row_start = pid * in_row_stride
    out_row_start = pid * out_row_stride
    offset = tl.arange(0, BLOCK_SIZE)
    mask = offset < n_cols
    a = tl.load(a_ptr + in_row_start + offset, mask=mask, other=0, eviction_policy="evict_first").to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(tl.mul(a, a)) / n_cols + eps)
    w = tl.load(w_ptr + offset, mask=mask, other=0).to(tl.float32)
    out = (a * inv_rms) * w
    tl.store(out_ptr + out_row_start + offset, out.to(out_ptr.dtype.element_ty), mask=mask)

def triton_rmsnorm_func(a:torch.Tensor, w:torch.Tensor, num_warps=4):
    assert a.shape[-1] == w.shape[-1]
    if a.stride(-1) != 1:
        a = a.contiguous()
    n_rows, n_cols = a.shape
    grid = lambda meta: (n_rows, )
    out = torch.empty_like(a)
    triton_rmsnorm[grid](a, out, w, n_cols, a.stride(0), out.stride(0), triton.next_power_of_2(n_cols), num_warps=num_warps)
    return out

if __name__ == "__main__":
    gpu_info = get_gpu_mem_specs()
    device = torch.device('cuda')
    dtypes = [torch.float16, torch.float32, torch.bfloat16]
    num_warps = [4]
    for num_warp in num_warps:
        for dtype in dtypes:
            correctness_shape = [(1, 64), (33, 768), (512, 2048), (2048, 2304), (4096, 4096), (128, 5120)]
            for shape in correctness_shape:
                print(shape)
                a = torch.randn(shape, device=device, dtype=dtype)
                w = torch.randn(shape[1], device=device, dtype=dtype)
                output_triton = triton_rmsnorm_func(a, w, num_warps=num_warp)
                output_torch = F.rms_norm(a, normalized_shape=(shape[1],), weight=w, eps=1e-6)
                print((output_triton - output_torch).abs().max())
    D = [2048, 2304, 4096]
    M = [1, 16, 512, 2048, 8192]
    num_warps = [2, 4, 8, 16]
    header = f"{'Shape':<14} | {'Kernel':<22} | {'ms':>8} | {'GB/s':>8} | {'Peak %':>7}"
    sep = "-" * len(header)
    for dtype in dtypes:
        print(f"\n=== {dtype} ({gpu_info['name']}, Peak: {gpu_info['peak_bw_gbps']:.1f} GB/s) ===")
        print(header)
        print(sep)
        for m in M:
            for d in D:
                shape = (m, d)
                a = torch.randn(shape, device=device, dtype=dtype)
                b = torch.randn((shape[1],), device=device, dtype=dtype)
                total_bytes = a.numel() * 2 * a.element_size() + b.numel() * 1 * b.element_size()
                benchmarks = [
                    ("naive.rms_norm", lambda: ref_rmsnorm(a, b)),
                    ("torch.rms_norm", lambda: F.rms_norm(a, normalized_shape=(shape[1],), weight=b, eps=1e-6)),
                ] + [
                    (f"triton_rms_norm(w={nw})", lambda nw=nw: triton_rmsnorm_func(a, b, num_warps=nw))
                    for nw in num_warps
                ]
                for name, fn in benchmarks:
                    ms, gbps, pct = do_bench(fn, total_bytes, gpu_info["peak_bw_gbps"])
                    print(f"{str(shape):<14} | {name:<22} | {ms:8.4f} | {gbps:8.2f} | {pct:6.1f}%")
                print(sep)
