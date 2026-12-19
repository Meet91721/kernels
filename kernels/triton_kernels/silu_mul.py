import triton, torch
import triton.language as tl
import torch.nn.functional as F
from kernels.helpers.bench import do_bench, get_gpu_mem_specs
from kernels.pytorch_kernels.w01_refs import ref_silu_mul

@triton.jit()
def triton_silu(a_ptr, b_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    a = tl.load(a_ptr + offset, mask=mask).to(tl.float32)
    b = tl.load(b_ptr + offset, mask=mask).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-a))
    out = a * sigmoid * b
    tl.store(out_ptr + offset, out.to(out_ptr.dtype.element_ty), mask=mask)

def triton_silu_func(a:torch.Tensor, b:torch.Tensor):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert a.is_contiguous() and b.is_contiguous()
    out = torch.empty_like(a)
    n_elements = a.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    triton_silu[grid](a, b, out, n_elements, 512)
    return out

if __name__ == "__main__":
    gpu_info = get_gpu_mem_specs()
    device = torch.device('cuda')
    dtypes = [torch.float16, torch.float32]
    for dtype in dtypes:
        correctness_shape = [(1,), (7,), (1023,), (1024,), (1025,), (33, 2049), (128, 5120), (33, 8193)]
        for shape in correctness_shape:
            a = torch.randn((shape), device=device, dtype=dtype)
            b = torch.randn((shape), device=device, dtype=dtype)
            output_triton = triton_silu_func(a, b)
            output_torch = F.silu(a) * b
            print((output_triton - output_torch).abs().max())
    benchmark_shapes = [(4096, 2048), (4096, 5120), (4096, 8192), (2048, 14336)]
    for dtype in dtypes:
        for shape in benchmark_shapes:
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
